"""3D convolution whose gradients are fast on Apple GPUs."""

import platform
from functools import cache

import torch
import torch.nn.functional as F
from torch import nn
from torch.autograd.function import once_differentiable

from src.device import compile_metal

# Channels that one SIMD group of the kernel handles, and its threads.
BLOCK, THREADS = 16, 32
# Memory per product without that kernel; more barely helps and raises the peak.
CHUNK_BYTES = 64 * 2**20
# On smaller grids the native gradients are as fast.
MIN_VOXELS = 16**3

# PyTorch on MPS takes a weight gradient by a convolution with a kernel as large as
# the volume. It is the product of the output gradient with the input shifted by
# each of the 27 taps, which Metal 4 multiplies in matrices.
KERNEL = """
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// Voxels of a row in one product.
constant constexpr int RUN = 32;
constexpr constant auto PRODUCT = matmul2d_descriptor(
    BLOCK, BLOCK, RUN, false, true, false,
    matmul2d_descriptor::mode::multiply_accumulate);

// A run of voxels from `first` on, for BLOCK channels; zeros outside the volume
// of `size` (width, height, depth, channels).
template <typename Matrix>
void load(thread Matrix& to, device const REAL* values, int4 size, int channel,
          int3 first, int stride) {
  int voxels = size.x * size.y * size.z;
  bool inside = all(first.yz >= 0 && first.yz < size.yz);
  device const REAL* row = values + (first.z * size.y + first.y) * size.x;
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < to.get_capacity(); i++) {
    auto at = to.get_multidimensional_index(i);
    int x = first.x + at[0] * stride, c = channel + at[1];
    bool valid = inside && x >= 0 && x < size.x && c < size.w;
    to[i] = valid ? row[c * voxels + x] : REAL(0);
  }
}

// One SIMD group per block of channels, output slice and depth tap. Its nine taps
// share the loaded output gradient; Metal has no arrays of their sums.
#define EACH_TAP(DO) DO(0) DO(1) DO(2) DO(3) DO(4) DO(5) DO(6) DO(7) DO(8)

kernel void weight_gradient(
    device float* sums, device const REAL* x, device const REAL* grad,
    constant long4& x_shape, constant long4& grad_shape, constant long& stride,
    uint3 group [[threadgroup_position_in_grid]]) {
  int4 x_size = int4(x_shape), size = int4(grad_shape);
  int blocks = (x_size.w + BLOCK - 1) / BLOCK, step = stride;
  int in = group.z % blocks * BLOCK, out = group.z / blocks * BLOCK;
  int volume = group.y / size.z, z = group.y % size.z;
  x += long(volume) * x_size.x * x_size.y * x_size.z * x_size.w;
  grad += long(volume) * size.x * size.y * size.z * size.w;
  sums += (group.y * 3 + group.x) * 9 * size.w * x_size.w;

  matmul2d<PRODUCT, execution_simdgroup> multiply;
  auto left = multiply.get_left_input_cooperative_tensor<REAL, REAL, float>();
  auto right = multiply.get_right_input_cooperative_tensor<REAL, REAL, float>();
#define CLEAR(tap) \\
  auto sum##tap = multiply.get_destination_cooperative_tensor< \\
      decltype(left), decltype(right), float>(); \\
  _Pragma("clang loop unroll(full)") \\
  for (ushort i = 0; i < sum##tap.get_capacity(); i++) sum##tap[i] = 0;
  EACH_TAP(CLEAR)

  for (int y = 0; y < size.y; y++)
    for (int first = 0; first < size.x; first += RUN) {
      load(left, grad, size, out, int3(first, y, z), 1);
#define ADD(tap) \\
      load(right, x, x_size, in, \\
           int3(first, y, z) * step + int3(tap % 3, tap / 3, group.x) - 1, step); \\
      multiply.run(left, right, sum##tap);
      EACH_TAP(ADD)
    }

#define STORE(tap) \\
  _Pragma("clang loop unroll(full)") \\
  for (ushort i = 0; i < sum##tap.get_capacity(); i++) { \\
    auto at = sum##tap.get_multidimensional_index(i); \\
    int c = in + at[0], o = out + at[1]; \\
    if (c < x_size.w && o < size.w) \\
      sums[(tap * size.w + o) * x_size.w + c] = sum##tap[i]; \\
  }
  EACH_TAP(STORE)
}
"""


class _Conv3dFunction(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type="mps", cast_inputs=torch.float16)
    def forward(ctx, x, weight, bias, stride):
        ctx.save_for_backward(x, weight)
        ctx.stride = stride
        return F.conv3d(x, weight, bias, stride, padding=1)

    @staticmethod
    @once_differentiable
    @torch.amp.custom_bwd(device_type="mps")
    def backward(ctx, output_grad):
        x, weight = ctx.saved_tensors
        input_grad = weight_grad = bias_grad = None
        if ctx.needs_input_grad[0]:
            input_grad = input_gradient(x, weight, output_grad, ctx.stride)
        if ctx.needs_input_grad[1]:
            if has_matrix_kernels():
                weight_grad = metal_weight_gradient(x, output_grad, ctx.stride)
            else:
                weight_grad = unfolded_weight_gradient(x, output_grad.contiguous())
        if ctx.needs_input_grad[2]:
            # MPS sums over one axis ten times faster than over four.
            rows = output_grad.transpose(0, 1).flatten(1)
            bias_grad = rows.sum(1, dtype=torch.float32)
        return input_grad, weight_grad, bias_grad, None


class Conv3d(nn.Conv3d):
    """Kernels of 1 or 3 voxels, padded to keep the size; those of 3 may stride."""

    def _conv_forward(self, x, weight, bias):
        # Anchor guidance needs only input gradients of frozen weights.
        needs_gradient = torch.is_grad_enabled() and (
            weight.requires_grad or x.requires_grad
        )
        if x.device.type != "mps" or not needs_gradient:
            return super()._conv_forward(x, weight, bias)
        if self.kernel_size == (1, 1, 1):
            # Summing pointwise gradients over the whole grid can overflow fp16.
            with torch.autocast("mps", enabled=False):
                out = torch.matmul(weight.flatten(1), x.flatten(2).float())
            if bias is not None:
                out = out + bias[:, None]
            return out.view(x.shape[0], -1, *x.shape[2:])
        stride = self.stride[0]
        small = x.shape[2:].numel() < MIN_VOXELS
        if small or (stride > 1 and not has_matrix_kernels()):
            return super()._conv_forward(x, weight, bias)
        return _Conv3dFunction.apply(x, weight, bias, stride)


def input_gradient(x, weight, output_grad, stride):
    """The convolution of the output gradient, spread over the input's grid, with
    the flipped weight. MPS runs the transposed convolution much more slowly."""
    if stride > 1:
        spread = output_grad.new_zeros(*output_grad.shape[:2], *x.shape[2:])
        spread[..., ::stride, ::stride, ::stride] = output_grad
        output_grad = spread
    flipped_weight = weight.flip((2, 3, 4)).transpose(0, 1)
    return F.conv3d(output_grad, flipped_weight, padding=1)


@cache
def has_matrix_kernels():
    # Compiled for macOS 26.0 or 26.1, the matrix products of Metal 4 give NaN.
    # torch.backends.mps.is_macos_or_newer cannot tell those from 26.2.
    version = platform.mac_ver()[0].split(".")
    return tuple(map(int, version[:2])) >= (26, 2)


def metal_weight_gradient(x, output_grad, stride):
    channels, out_channels = x.shape[1], output_grad.shape[1]
    blocks = -(-channels // BLOCK) * -(-out_channels // BLOCK)
    slices = output_grad.shape[0] * output_grad.shape[2]
    sums = torch.empty(slices, 27, out_channels, channels, device=x.device)
    x_size, size = (tuple(v.shape[:0:-1]) for v in (x, output_grad))
    compile_metal(KERNEL, x.dtype, BLOCK=BLOCK).weight_gradient(
        sums,
        x.contiguous(),
        output_grad.contiguous(),
        x_size,
        size,
        stride,
        threads=[3 * THREADS, slices, blocks],
        group_size=[THREADS, 1, 1],
    )
    return sums.sum(0).permute(1, 2, 0).unflatten(-1, (3, 3, 3))


def unfolded_weight_gradient(x, output_grad, kernel=3):
    """For a stride of 1: a matrix product per slice and depth tap, with the taps
    of each plane unfolded."""
    batch, channels, depth, height, width = x.shape
    out_channels = output_grad.shape[1]
    pad = kernel // 2
    plane_taps = kernel * kernel
    pixels = height * width
    grad_channels_last = output_grad.permute(0, 2, 3, 4, 1)
    slice_bytes = batch * channels * plane_taps * pixels * x.element_size()
    slices_per_chunk = max(1, CHUNK_BYTES // slice_bytes - 2 * pad)
    dtype = torch.promote_types(x.dtype, torch.float32)
    weight_grad = x.new_zeros(kernel, channels * plane_taps, out_channels, dtype=dtype)
    for start in range(0, depth, slices_per_chunk):
        size = min(slices_per_chunk, depth - start)
        low, high = max(start - pad, 0), min(start + size + pad, depth)
        missing_before, missing_after = low - (start - pad), start + size + pad - high
        padded = F.pad(
            x[:, :, low:high], (0, 0, 0, 0, missing_before, missing_after)
        ).transpose(1, 2)
        columns = F.unfold(
            padded.reshape(-1, channels, height, width), kernel, padding=pad
        ).view(batch, size + 2 * pad, channels * plane_taps, pixels)
        grad_chunk = grad_channels_last[:, start : start + size].reshape(
            batch * size, pixels, out_channels
        )
        for depth_tap in range(kernel):
            tap_columns = columns[:, depth_tap : depth_tap + size].reshape(
                batch * size, channels * plane_taps, pixels
            )
            weight_grad[depth_tap] += torch.bmm(tap_columns, grad_chunk).sum(
                0, dtype=dtype
            )
    return weight_grad.view(kernel, channels, kernel, kernel, out_channels).permute(
        4, 1, 0, 2, 3
    )
