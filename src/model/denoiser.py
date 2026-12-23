import math
from functools import cache

import torch
import torch.nn.functional as F
from torch import nn

from src.model.conv import Conv3d
from src.model.layers import SinusoidalEmbedding, build_embedding_mlp, run_block

INV_SQRT_TWO = 1.0 / math.sqrt(2.0)
NORM_EPS = 1.0e-5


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


class DenoiserBlock(nn.Module):
    def __init__(self, channels, embedding_channels):
        super().__init__()
        self.norm1 = AdaptiveNorm(channels, embedding_channels)
        self.conv1 = Conv3d(channels, channels, 3, padding=1)
        self.norm2 = AdaptiveNorm(channels, embedding_channels)
        self.conv2 = Conv3d(channels, channels, 3, padding=1)

    def forward(self, x, embedding):
        residual = self.conv1(self.norm1(x, embedding))
        residual = self.conv2(self.norm2(residual, embedding))
        return (x + residual) * INV_SQRT_TWO


class Upsample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = Conv3d(in_channels, out_channels, 3, padding=1)

    def forward(self, x, size):
        # Convolving before enlarging costs an eighth of convolving after.
        return F.interpolate(self.conv(x), size=size, mode="nearest")


class Denoiser3D(nn.Module):
    """3D U-Net from x_t+1 to the logits of the clean volume x_0.

    The input convolution reads x_t+1, the depth encoding of every voxel row
    (src/data/depth.py) and, for SR, the coarse LR fractions on the output
    grid. Time and latent (and for SR the coarse corruption level) set the
    scale and shift of every block's norms.
    """

    def __init__(
        self,
        num_phases,
        channels,
        embedding_channels,
        latent_channels,
        depth_channels,
        gradient_checkpointing,
        coarse_enabled,
    ):
        super().__init__()
        widths = tuple(channels)
        self.gradient_checkpointing = gradient_checkpointing
        self.coarse_enabled = coarse_enabled
        self.depth_channels = depth_channels

        self.time_embedding = SinusoidalEmbedding(embedding_channels)
        self.time_mlp = build_embedding_mlp(embedding_channels, embedding_channels)
        self.latent_mlp = build_embedding_mlp(latent_channels, embedding_channels)
        inputs = num_phases * (2 if coarse_enabled else 1) + depth_channels
        self.input = Conv3d(inputs, widths[0], 3, padding=1)
        self.corruption_mlp = (
            build_embedding_mlp(1, embedding_channels) if coarse_enabled else None
        )

        self.encoder = nn.ModuleList()
        self.downsample = nn.ModuleList()
        for level, width in enumerate(widths):
            self.encoder.append(DenoiserBlock(width, embedding_channels))
            if level + 1 < len(widths):
                self.downsample.append(
                    nn.Sequential(
                        Conv3d(width, width, 3, stride=2, padding=1),
                        Conv3d(width, widths[level + 1], 1),
                    )
                )

        self.middle = nn.ModuleList(
            DenoiserBlock(widths[-1], embedding_channels) for _ in range(2)
        )

        self.upsample = nn.ModuleList()
        self.decoder = nn.ModuleList()
        width = widths[-1]
        for skip_width in reversed(widths[:-1]):
            self.upsample.append(Upsample(width, skip_width))
            self.decoder.append(DenoiserBlock(skip_width, embedding_channels))
            width = skip_width

        self.output_norm = ChannelNorm(widths[0])
        self.output = Conv3d(widths[0], num_phases, 3, padding=1)

    def forward(self, x_current, transition, latent, **conditions):
        """The predicted clean volume, in [-1, 1]."""
        return self.decode(
            self.predict_logits(x_current, transition, latent, **conditions)
        )

    def predict_logits(
        self, x_current, transition, latent, depth, coarse=None, corruption_level=None
    ):
        """depth [B, depth_channels, D]: the encoding of each z row; coarse
        [B, K, D, H, W] fractions in [0, 1] and corruption_level [B] for SR."""
        batch, _, *shape = x_current.shape
        if depth.shape != (batch, self.depth_channels, shape[0]):
            raise ValueError("depth must hold the encoding of every z row.")
        if self.coarse_enabled != (coarse is not None):
            raise ValueError("SR denoisers, and only they, take coarse fractions.")
        inputs = [x_current, depth[..., None, None].expand(-1, -1, *shape)]
        embedding = self.embed(transition, latent)
        if self.coarse_enabled:
            if coarse.shape != x_current.shape:
                raise ValueError("coarse fractions must lie on the output grid.")
            inputs.append(coarse.mul(2).sub(1))
            if corruption_level is None:
                corruption_level = x_current.new_zeros(batch)
            embedding = embedding + self.corruption_mlp(corruption_level[:, None])
        return self._run_unet(self.input(torch.cat(inputs, 1)), embedding)

    def embed(self, transition, latent):
        time = self.time_mlp(self.time_embedding(transition, len(latent)))
        return (time + self.latent_mlp(latent)) * INV_SQRT_TWO

    @staticmethod
    def decode(logits):
        return 2.0 * logits.softmax(dim=1) - 1.0

    def _run_unet(self, x, embedding):
        checkpointing = self.gradient_checkpointing and self.training
        skips = []
        for level, block in enumerate(self.encoder):
            x = run_block(block, x, embedding, checkpointing)
            if level < len(self.downsample):
                skips.append(x)
                x = self.downsample[level](x)

        for block in self.middle:
            x = run_block(block, x, embedding, checkpointing)

        for upsample, block, skip in zip(
            self.upsample, self.decoder, reversed(skips), strict=True
        ):
            # Adding the skip keeps the decoder narrower than concatenating it.
            x = (upsample(x, size=skip.shape[-3:]) + skip) * INV_SQRT_TWO
            x = run_block(block, x, embedding, checkpointing)

        return self.output(self.output_norm(x))


def norm_silu(x, scale, shift):
    """Normalize every voxel over its channels, scale and shift [B, C], SiLU."""
    # One dtype and no stray requires_grad keep the MPS kernel from recompiling.
    scale, shift = (v[:, :, None, None, None].float() for v in (scale, shift))
    if not torch.is_grad_enabled():
        scale, shift = scale.detach(), shift.detach()
    apply = compile_norm_silu() if x.device.type == "mps" else apply_norm_silu
    return apply(x, scale, shift, NORM_EPS)


@cache
def compile_norm_silu():
    # On MPS one compiled kernel is faster and uses less memory than eager steps.
    return torch.compile(apply_norm_silu)


def apply_norm_silu(x, scale, shift, eps):
    dtype = x.dtype
    normalized = x.float()
    variance, mean = torch.var_mean(normalized, dim=1, keepdim=True, correction=0)
    normalized = ((normalized - mean) * torch.rsqrt(variance + eps)).to(dtype)
    return F.silu(normalized * scale.to(dtype) + shift.to(dtype))
