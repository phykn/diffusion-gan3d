import pytest
import torch
import torch.nn.functional as F

from src.model.critic import PairCritic2D
from src.model.denoiser import (
    NORM_EPS,
    ChannelNorm,
    Denoiser3D,
    apply_norm_silu,
    norm_silu,
)

MPS = torch.backends.mps.is_available()


def _denoiser(**kwargs):
    options = dict(
        num_phases=3,
        channels=(4, 8),
        embedding_channels=8,
        latent_channels=4,
        depth_channels=2,
        gradient_checkpointing=False,
        coarse_enabled=False,
    )
    return Denoiser3D(**{**options, **kwargs})


def _critic(**kwargs):
    options = dict(
        num_phases=3,
        channels=(4, 8),
        embedding_channels=8,
        depth_channels=0,
        gradient_checkpointing=False,
        pyramid_min_size=16,
    )
    return PairCritic2D(**{**options, **kwargs})


def _depth(x, channels=2):
    """A depth encoding of every z row of x."""
    return torch.rand(x.shape[0], channels, x.shape[2]) * 2 - 1


def _inputs(batch=1, size=(4, 4, 4), phases=3):
    torch.manual_seed(0)
    return torch.randn(batch, phases, *size), torch.randn(batch, 4)


def test_channel_norm_preserves_large_half_precision_features():
    inputs = torch.tensor([-1000.0, 500.0, 1000.0, -500.0], dtype=torch.float16)
    inputs = inputs.reshape(1, 4, 1, 1, 1).requires_grad_()
    norm = ChannelNorm(4)
    output = norm(inputs)
    expected = norm(inputs.detach().float()).to(inputs.dtype)

    assert output.dtype == inputs.dtype
    assert torch.allclose(output, expected, atol=1e-3, rtol=1e-3)
    output[:, 0].sum().backward()
    assert bool(torch.isfinite(inputs.grad).all())
    assert bool((inputs.grad != 0).any())


@pytest.mark.skipif(not MPS, reason="MPS unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_apple_gpu_fused_norm_matches_the_eager_one(dtype):
    torch.manual_seed(0)
    inputs = torch.randn(2, 8, 6, 7, 9, device="mps", dtype=dtype) * 3
    scale = torch.randn(2, 8, device="mps", dtype=dtype) + 1
    shift = torch.randn(2, 8, device="mps", dtype=dtype)
    weights = torch.randn_like(inputs)

    def eager_norm(x, scale, shift):
        scale, shift = (v[:, :, None, None, None] for v in (scale, shift))
        return apply_norm_silu(x, scale, shift, NORM_EPS)

    results = []
    for norm in (norm_silu, eager_norm):
        values = [v.clone().requires_grad_() for v in (inputs, scale, shift)]
        output = norm(*values)
        (output.float() * weights.float()).sum().backward()
        results.append([output, *(v.grad for v in values)])
    tolerance = 1e-5 if dtype == torch.float32 else 2e-2
    for fused, eager in zip(*results):
        assert fused.dtype == eager.dtype == dtype
        torch.testing.assert_close(fused, eager, rtol=tolerance, atol=tolerance)


@pytest.mark.skipif(not MPS, reason="MPS unavailable")
def test_apple_gpu_fused_norm_compiles_once_per_grad_mode():
    # fp32 affine weights, fp16 modulation and frozen EMA weights share one
    # kernel per grad mode instead of using up the recompile limit.
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()
    affine = ChannelNorm(8).to("mps")
    x = torch.randn(2, 8, 4, 4, 4, device="mps", dtype=torch.float16)
    modulation = torch.randn(
        1, 8, device="mps", dtype=torch.float16, requires_grad=True
    )
    for grad in (True, False):
        with torch.set_grad_enabled(grad):
            affine(x)
            norm_silu(x, modulation, modulation)
    affine.requires_grad_(False)
    with torch.no_grad():
        affine(x)
    assert counters["stats"]["unique_graphs"] == 2


def test_3d_norm_is_independent_at_each_spatial_position():
    norm = ChannelNorm(4)
    inputs = torch.randn(2, 4, 3, 4, 5)
    changed = inputs.clone()
    changed[:, :, -1, -1, -1].add_(100.0 * torch.randn(2, 4))
    output, changed_output = norm(inputs), norm(changed)
    assert torch.equal(output[:, :, 0, 0, 0], changed_output[:, :, 0, 0, 0])
    normalized = F.layer_norm(inputs.movedim(1, -1), (4,)).movedim(-1, 1)
    assert torch.allclose(output, F.silu(normalized), atol=1.0e-6)
    assert norm(inputs.half()).dtype == torch.float16


def test_clean_output_is_a_latent_conditioned_simplex_with_gradients():
    model = _denoiser()
    inputs = torch.randn(2, 3, 4, 6, 8, requires_grad=True)
    depth = _depth(inputs)
    latent = torch.ones(2, 4, requires_grad=True)
    first = model(inputs, 1, torch.zeros(2, 4), depth=depth)
    clean = model(inputs, 1, latent, depth=depth)
    probs = (clean + 1.0) / 2.0
    assert clean.shape == inputs.shape
    assert -1.0 <= float(clean.detach().min()) <= float(clean.detach().max()) <= 1.0
    torch.testing.assert_close(probs.sum(1), torch.ones_like(probs[:, 0]))
    assert not torch.equal(first, clean)
    assert not torch.equal(clean, model(inputs, 0, latent, depth=depth))
    assert not torch.equal(clean, model(inputs, 1, latent, depth=depth.flip(-1)))
    clean.square().mean().backward()
    for grad in (inputs.grad, latent.grad):
        assert bool(torch.isfinite(grad).all()) and float(grad.abs().sum()) > 0


def test_depth_must_cover_every_z_row():
    model = _denoiser()
    x, latent = _inputs()
    with pytest.raises(ValueError, match="every z row"):
        model(x, 0, latent, depth=torch.zeros(1, 2, 3))


def test_sr_denoiser_takes_coarse_fractions():
    model = _denoiser(coarse_enabled=True).eval()
    x, latent = _inputs()
    depth = _depth(x)
    coarse = torch.full_like(x, 1 / 3)
    with torch.no_grad():
        clean = model(x, 0, latent, depth=depth, coarse=coarse)
        corrupted = model(
            x,
            0,
            latent,
            depth=depth,
            coarse=coarse,
            corruption_level=torch.tensor([0.5]),
        )
    assert clean.shape == x.shape and not torch.equal(clean, corrupted)
    with pytest.raises(ValueError, match="coarse"):
        model(x, 0, latent, depth=depth)
    with pytest.raises(ValueError, match="coarse"):
        _denoiser()(x, 0, latent, depth=depth, coarse=coarse)


def test_single_voxel_bottleneck_is_supported():
    model = _denoiser(channels=(4, 8, 16, 32))
    x = torch.randn(1, 3, 8, 8, 8)
    output = model(x, 0, torch.zeros(1, 4), depth=_depth(x))
    assert output.shape == (1, 3, 8, 8, 8)


def test_critic_scores_pairs_at_every_pyramid_level():
    critic = _critic(pyramid_min_size=4)
    previous = torch.randn(2, 3, 16, 16, requires_grad=True)
    current = torch.randn(2, 3, 16, 16, requires_grad=True)
    scores = critic(previous, current, None, 9)
    assert [logits.shape for logits in scores] == [(2,)] * 3
    sum(logits.sum() for logits in scores).backward()
    assert float(current.grad.abs().sum()) > 0


def test_critic_blocks_start_as_the_identity():
    # Fix-up: each residual branch ends in a zero convolution.
    critic = _critic()
    x = torch.randn(1, 4, 8, 8)
    embedding = torch.randn(1, 8)
    for block in critic.blocks[:1]:
        torch.testing.assert_close(block(x, embedding), x)


def test_side_critic_reads_the_depth_of_its_rows():
    critic = _critic(depth_channels=2)
    with torch.no_grad():
        for block in critic.blocks:
            block.conv2.weight.normal_()
        critic.depth_projection.weight.normal_()
    x = torch.randn(1, 3, 8, 8)
    depth = torch.rand(1, 2, 8)
    plain = critic(x, x, depth, 0)[0]
    assert plain.shape == (1,)
    assert not torch.equal(plain, critic(x, x, depth.flip(-1), 0)[0])
    with pytest.raises(ValueError, match="depth of every row"):
        critic(x, x, None, 0)


def test_gradient_checkpointing_keeps_outputs_and_gradients():
    torch.manual_seed(0)
    results = []
    for checkpointing in (False, True):
        torch.manual_seed(1)
        model = _denoiser(gradient_checkpointing=checkpointing).train()
        critic = _critic(gradient_checkpointing=checkpointing).train()
        x, latent = _inputs()
        out = model(x, 0, latent, depth=_depth(x))
        scores = critic(out[:, :, 0], out[:, :, 1], None, 0)
        scores[0].sum().backward()
        results.append(
            [
                out.detach(),
                *(p.grad.clone() for p in model.parameters() if p.grad is not None),
            ]
        )
    for plain, checkpointed in zip(*results, strict=True):
        torch.testing.assert_close(plain, checkpointed)
