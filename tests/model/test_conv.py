import pytest
import torch
from torch import nn

from src.model import conv
from src.model.conv import Conv3d, unfolded_weight_gradient

MPS = torch.backends.mps.is_available()


@pytest.mark.parametrize("chunk_bytes", [conv.CHUNK_BYTES, 1])
def test_unfolded_weight_gradient_matches_the_native_one(monkeypatch, chunk_bytes):
    # One-byte chunks split every depth slice, covering both padded ends.
    monkeypatch.setattr(conv, "CHUNK_BYTES", chunk_bytes)
    torch.manual_seed(0)
    x = torch.randn(2, 3, 5, 6, 7, dtype=torch.float64)
    grad = torch.randn(2, 4, 5, 6, 7, dtype=torch.float64)
    expected = torch.nn.grad.conv3d_weight(x, (4, 3, 3, 3, 3), grad, padding=1)
    torch.testing.assert_close(unfolded_weight_gradient(x, grad), expected)


def test_cpu_keeps_the_native_convolution():
    layer = Conv3d(2, 3, 3, padding=1)
    out = layer(torch.randn(1, 2, 32, 32, 32))
    assert type(out.grad_fn).__name__ == "ConvolutionBackward0"
    assert set(layer.state_dict()) == set(nn.Conv3d(2, 3, 3).state_dict())


@pytest.mark.skipif(not MPS, reason="MPS unavailable")
@pytest.mark.parametrize("older_macos", [False, True])
@pytest.mark.parametrize("bias,stride", [(True, 1), (False, 1), (True, 2)])
def test_apple_gpu_gradients_match_the_native_convolution(
    monkeypatch, bias, stride, older_macos
):
    if older_macos:
        monkeypatch.setattr(conv, "has_matrix_kernels", lambda: False)
    torch.manual_seed(0)
    # More channels and voxels per row than the kernel takes at once.
    options = dict(stride=stride, padding=1, bias=bias)
    native = nn.Conv3d(3, 18, 3, **options).to("mps")
    layer = Conv3d(3, 18, 3, **options).to("mps")
    layer.load_state_dict(native.state_dict())
    x = torch.randn(2, 3, 16, 17, 35, device="mps")
    grads = []
    for module in (native, layer):
        inputs = x.clone().requires_grad_()
        out = module(inputs)
        out.square().mean().backward()
        grads.append([inputs.grad, *(p.grad for p in module.parameters())])
    # Without the kernel, strided layers stay native.
    own = type(out.grad_fn).__name__ == "_Conv3dFunctionBackward"
    assert own == (stride == 1 or not older_macos)
    for fast, reference in zip(*grads):
        torch.testing.assert_close(fast, reference, rtol=1e-4, atol=1e-6)


@pytest.mark.skipif(not MPS, reason="MPS unavailable")
@pytest.mark.parametrize("bias", [True, False])
def test_apple_gpu_pointwise_gradients_match_the_native_convolution(bias):
    torch.manual_seed(0)
    native = nn.Conv3d(6, 4, 1, bias=bias).to("mps")
    layer = Conv3d(6, 4, 1, bias=bias).to("mps")
    layer.load_state_dict(native.state_dict())
    x = torch.randn(2, 6, 5, 6, 7, device="mps")
    grads = []
    for module in (native, layer):
        inputs = x.clone().requires_grad_()
        out = module(inputs)
        (
            out * torch.linspace(-1, 1, out.numel(), device="mps").view_as(out)
        ).sum().backward()
        grads.append([out, inputs.grad, *(p.grad for p in module.parameters())])
    assert type(out.grad_fn).__name__ != "ConvolutionBackward0"
    for fast, reference in zip(*grads):
        torch.testing.assert_close(fast, reference, rtol=1e-4, atol=1e-6)


@pytest.mark.skipif(not MPS, reason="MPS unavailable")
@pytest.mark.parametrize("kernel,dtype", [(3, torch.float16), (1, torch.float32)])
def test_apple_gpu_half_precision_keeps_the_fast_gradients(kernel, dtype):
    torch.manual_seed(0)
    native = nn.Conv3d(3, 4, kernel, padding=kernel // 2).to("mps")
    layer = Conv3d(3, 4, kernel, padding=kernel // 2).to("mps")
    layer.load_state_dict(native.state_dict())
    x = torch.randn(2, 3, 32, 32, 32, device="mps")
    grads = []
    for module, half in ((native, False), (layer, True)):
        inputs = x.clone().requires_grad_()
        with torch.autocast("mps", dtype=torch.float16, enabled=half):
            out = module(inputs)
        # A sum keeps fp16 gradients clear of subnormals, as the GradScaler does.
        out.float().square().sum().backward()
        grads.append([out, inputs.grad, *(p.grad for p in module.parameters())])
    assert out.dtype == dtype
    assert type(out.grad_fn).__name__ != "ConvolutionBackward0"
    assert all(p.grad.dtype == torch.float32 for p in layer.parameters())
    for fast, reference in zip(*grads):
        error = (fast.float() - reference).abs().max() / reference.abs().max()
        assert error < 2e-3


@pytest.mark.skipif(not MPS, reason="MPS unavailable")
@pytest.mark.parametrize("kernel", [3, 1])
def test_apple_gpu_frozen_weights_take_the_fast_input_gradient(kernel):
    # Anchor guidance differentiates the frozen denoiser with respect to its input.
    torch.manual_seed(0)
    native = nn.Conv3d(3, 4, kernel, padding=kernel // 2).to("mps")
    layer = Conv3d(3, 4, kernel, padding=kernel // 2).to("mps")
    layer.load_state_dict(native.state_dict())
    x = torch.randn(2, 3, 32, 32, 32, device="mps")
    grads = []
    for module in (native.requires_grad_(False), layer.requires_grad_(False)):
        inputs = x.clone().requires_grad_()
        out = module(inputs)
        grads.append(torch.autograd.grad(out.square().mean(), inputs)[0])
    assert type(out.grad_fn).__name__ != "ConvolutionBackward0"
    torch.testing.assert_close(grads[1], grads[0], rtol=1e-4, atol=1e-6)


@pytest.mark.skipif(not MPS, reason="MPS unavailable")
def test_apple_gpu_small_grids_keep_the_native_convolution():
    layer = Conv3d(2, 3, 3, padding=1).to("mps")
    out = layer(torch.randn(1, 2, 8, 8, 8, device="mps"))
    assert type(out.grad_fn).__name__ == "ConvolutionBackward0"
