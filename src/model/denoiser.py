from functools import cache, partial

import torch
import torch.nn.functional as F
from torch import nn

from src.model.conv import Conv3d
from src.model.layers import (
    INV_SQRT_TWO,
    AdaptiveResBlock,
    SinusoidalEmbedding,
    build_embedding_mlp,
    run_block,
)


class ChannelNormSiLU3D(nn.Module):
    def __init__(self, channels, affine=True):
        super().__init__()
        if affine:
            self.scale = nn.Parameter(torch.ones(channels))
            self.shift = nn.Parameter(torch.zeros(channels))
        else:
            self.register_parameter("scale", None)
            self.register_parameter("shift", None)

    def forward(self, x, scale=None, shift=None):
        if scale is None:
            per_channel = (1, -1, 1, 1, 1)
            scale, shift = self.scale.view(per_channel), self.shift.view(per_channel)
        # One dtype and no stray requires_grad keep the MPS kernel from recompiling.
        scale, shift = scale.float(), shift.float()
        if not torch.is_grad_enabled():
            scale, shift = scale.detach(), shift.detach()
        norm_silu = compile_norm_silu() if x.device.type == "mps" else apply_norm_silu
        return norm_silu(x, scale, shift, 1.0e-5)


class Upsample3D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = Conv3d(in_channels, out_channels, 3, padding=1)

    def forward(self, x, size):
        # Convolving before enlarging costs an eighth of convolving after.
        return F.interpolate(self.conv(x), size=size, mode="nearest")


class Denoiser3D(nn.Module):
    """3D U-Net from x_t to the logits of x_0.

    The input convolution reads x_t, the depth encoding of every voxel row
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
        self.downsample_factor = 2 ** (len(widths) - 1)
        self.gradient_checkpointing = gradient_checkpointing
        self.coarse_enabled = coarse_enabled
        self.depth_channels = depth_channels

        self.time_emb = SinusoidalEmbedding(embedding_channels)
        self.time_mlp = build_embedding_mlp(embedding_channels, embedding_channels)
        self.latent_mlp = build_embedding_mlp(latent_channels, embedding_channels)
        inputs = num_phases * (2 if coarse_enabled else 1) + depth_channels
        self.input = Conv3d(inputs, widths[0], 3, padding=1)
        self.corruption_mlp = (
            build_embedding_mlp(1, embedding_channels) if coarse_enabled else None
        )

        make_block = partial(AdaptiveResBlock, ChannelNormSiLU3D, Conv3d)
        self.encoder = nn.ModuleList()
        self.downsample = nn.ModuleList()
        for level, width in enumerate(widths):
            self.encoder.append(make_block(width, embedding_channels))
            if level + 1 < len(widths):
                self.downsample.append(
                    nn.Sequential(
                        Conv3d(width, width, 3, stride=2, padding=1),
                        Conv3d(width, widths[level + 1], 1),
                    )
                )

        self.middle = nn.ModuleList(
            make_block(widths[-1], embedding_channels) for _ in range(2)
        )

        self.upsample = nn.ModuleList()
        self.decoder = nn.ModuleList()
        width = widths[-1]
        for skip_width in reversed(widths[:-1]):
            self.upsample.append(Upsample3D(width, skip_width))
            self.decoder.append(make_block(skip_width, embedding_channels))
            width = skip_width

        self.output_norm = ChannelNormSiLU3D(widths[0])
        self.output = Conv3d(widths[0], num_phases, 3, padding=1)

    def forward(self, x_current, time, latent, **conditions):
        return self.decode(self.predict_logits(x_current, time, latent, **conditions))

    def predict_logits(
        self, x_current, time, latent, depth, coarse=None, corruption_level=None
    ):
        """depth [B, depth_channels, D]: the encoding of each z row; coarse
        [B, K, D, H, W] fractions in [0, 1] and corruption_level [B] for SR."""
        batch, _, *shape = x_current.shape
        if depth.shape != (batch, self.depth_channels, shape[0]):
            raise ValueError("depth must hold the encoding of every z row.")
        if self.coarse_enabled != (coarse is not None):
            raise ValueError("SR denoisers, and only they, take coarse fractions.")
        inputs = [
            x_current,
            depth.to(x_current)[..., None, None].expand(-1, -1, *shape),
        ]
        embedding = self.embed(time, latent.to(x_current))
        if self.coarse_enabled:
            if coarse.shape != x_current.shape:
                raise ValueError("coarse fractions must lie on the output grid.")
            inputs.append(coarse.to(x_current).mul(2).sub(1))
            if corruption_level is None:
                corruption_level = x_current.new_zeros(batch)
            level = corruption_level.to(x_current).reshape(-1, 1)
            embedding = embedding + self.corruption_mlp(level)
        return self._run_unet(self.input(torch.cat(inputs, 1)), embedding)

    def embed(self, time, latent):
        time_embedding = self.time_mlp(
            self.time_emb(time.to(latent.device)).to(dtype=latent.dtype)
        )
        return (time_embedding + self.latent_mlp(latent)) * INV_SQRT_TWO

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


def apply_norm_silu(x, scale, shift, eps):
    dtype = x.dtype
    normalized = x.float()
    variance, mean = torch.var_mean(normalized, dim=1, keepdim=True, correction=0)
    normalized = ((normalized - mean) * torch.rsqrt(variance + eps)).to(dtype)
    return F.silu(normalized * scale.to(dtype) + shift.to(dtype))


@cache
def compile_norm_silu():
    # On MPS one compiled kernel is faster and uses less memory than eager steps.
    return torch.compile(apply_norm_silu)
