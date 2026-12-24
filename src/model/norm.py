"""Norm over the channels of each voxel, then a scale, a shift and SiLU."""

import torch
import torch.nn.functional as F
from torch import nn
from torch.autograd.function import once_differentiable

from src.device import compile_metal

EPS = 1.0e-5
# Voxels that one thread of the gradient kernel sums over.
RUN = 64

# PyTorch on MPS computes this norm many times slower, eagerly or compiled: its
# reductions start one thread per value. One thread per voxel needs none.
KERNELS = """
#include <metal_stdlib>
using namespace metal;

// Normalizes the channels of one voxel into n; returns 1 / their deviation.
float normalize(device const REAL* x, uint first, uint voxels, thread float* n) {
  float mean = 0, variance = 0;
  for (int c = 0; c < CHANNELS; c++) mean += n[c] = float(x[first + c * voxels]);
  mean /= CHANNELS;
  for (int c = 0; c < CHANNELS; c++) variance += pow(n[c] -= mean, 2);
  float inverse = precise::rsqrt(variance / CHANNELS + EPS);
  for (int c = 0; c < CHANNELS; c++) n[c] = float(REAL(n[c] * inverse));
  return inverse;
}

kernel void forward(
    device REAL* out, device const REAL* x, constant float* scale,
    constant float* shift, constant uint& voxels,
    uint2 position [[thread_position_in_grid]]) {
  uint channel = position.y * CHANNELS, first = channel * voxels + position.x;
  float n[CHANNELS];
  normalize(x, first, voxels, n);
  for (int c = 0; c < CHANNELS; c++) {
    REAL y = REAL(n[c]) * REAL(scale[channel + c]) + REAL(shift[channel + c]);
    out[first + c * voxels] = REAL(float(y) / (1 + precise::exp(-float(y))));
  }
}

kernel void backward(
    device REAL* x_grad, device float* sums, device const REAL* out_grad,
    device const REAL* x, constant float* scale, constant float* shift,
    constant uint& voxels, uint2 position [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]]) {
  uint channel = position.y * CHANNELS;
  float scale_sum[CHANNELS] = {0}, shift_sum[CHANNELS] = {0};
  // A stride of the grid width: neighbouring threads read neighbouring voxels.
  for (uint voxel = position.x; voxel < voxels; voxel += grid.x) {
    uint first = channel * voxels + voxel;
    float n[CHANNELS], g[CHANNELS], mean = 0, along = 0;
    float inverse = normalize(x, first, voxels, n);
    for (int c = 0; c < CHANNELS; c++) {
      REAL s = REAL(scale[channel + c]);
      float y = float(REAL(n[c]) * s + REAL(shift[channel + c]));
      float gate = 1 / (1 + precise::exp(-y));
      g[c] = float(out_grad[first + c * voxels]) * gate * (1 + y * (1 - gate));
      shift_sum[c] += g[c];
      scale_sum[c] += g[c] * n[c];
      g[c] *= float(s);
      mean += g[c] / CHANNELS;
      along += g[c] * n[c] / CHANNELS;
    }
    for (int c = 0; c < CHANNELS; c++)
      x_grad[first + c * voxels] = REAL(inverse * (g[c] - mean - n[c] * along));
  }
  device float* mine = sums + (position.y * grid.x + position.x) * 2 * CHANNELS;
  for (int c = 0; c < CHANNELS; c++) {
    mine[c] = scale_sum[c];
    mine[CHANNELS + c] = shift_sum[c];
  }
}
"""


class ChannelNorm(nn.Module):
    """Channel norm with learned scale and shift, then SiLU."""

    def __init__(self, channels):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(channels))
        self.shift = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        return norm_silu(x, self.scale[None], self.shift[None])


class AdaptiveNorm(nn.Module):
    """Channel norm with scale and shift from the embedding, then SiLU."""

    def __init__(self, channels, embedding_channels):
        super().__init__()
        self.affine = nn.Linear(embedding_channels, 2 * channels)

    def forward(self, x, embedding):
        scale, shift = self.affine(F.silu(embedding)).chunk(2, dim=1)
        return norm_silu(x, 1.0 + scale, shift)


def norm_silu(x, scale, shift):
    """x [B, C, D, H, W] with scale and shift [B or 1, C]."""
    if x.device.type != "mps":
        return eager_norm_silu(x, scale, shift)
    scale, shift = (v.float().expand(x.shape[:2]).contiguous() for v in (scale, shift))
    return _NormSiLU.apply(x.contiguous(), scale, shift)


def eager_norm_silu(x, scale, shift):
    dtype = x.dtype
    scale, shift = (v[:, :, None, None, None].to(dtype) for v in (scale, shift))
    normalized = x.float()
    variance, mean = torch.var_mean(normalized, dim=1, keepdim=True, correction=0)
    normalized = ((normalized - mean) * torch.rsqrt(variance + EPS)).to(dtype)
    return F.silu(normalized * scale + shift)


class _NormSiLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, shift):
        ctx.save_for_backward(x, scale, shift)
        batch, channels = x.shape[:2]
        voxels = x[0, 0].numel()
        out = torch.empty_like(x)
        kernels(channels, x.dtype).forward(
            out, x, scale, shift, voxels, threads=[voxels, batch]
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, out_grad):
        x, scale, shift = ctx.saved_tensors
        batch, channels = x.shape[:2]
        voxels = x[0, 0].numel()
        runs = -(-voxels // RUN)
        x_grad = torch.empty_like(x)
        sums = torch.empty(batch, runs, 2, channels, device=x.device)
        kernels(channels, x.dtype).backward(
            x_grad,
            sums,
            out_grad.contiguous(),
            x,
            scale,
            shift,
            voxels,
            threads=[runs, batch],
        )
        return x_grad, *sums.sum(1).unbind(1)


def kernels(channels, dtype):
    return compile_metal(KERNELS, dtype, CHANNELS=channels, EPS=f"{EPS}f")
