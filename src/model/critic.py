import torch
import torch.nn.functional as F
from torch import nn

from src.device import adaptive_pool
from src.model.layers import SinusoidalEmbedding, build_embedding_mlp, run_block

NEGATIVE_SLOPE = 0.2


class CriticBlock(nn.Module):
    """Residual block without normalization (R3GAN). The time embedding is
    added to the features, and the branch's last convolution starts at zero
    (fix-up), so every block starts as the identity."""

    def __init__(self, channels, embedding_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.time = nn.Linear(embedding_channels, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x, embedding):
        residual = self.conv1(F.leaky_relu(x, NEGATIVE_SLOPE))
        residual = residual + self.time(embedding)[..., None, None]
        residual = self.conv2(F.leaky_relu(residual, NEGATIVE_SLOPE))
        return x + residual


class PairCritic2D(nn.Module):
    """Scores a pair of noisy sections (x_t, x_t+1) of one plane at step t, at
    the full size and at halved sizes down to pyramid_min_size. Side planes
    also read the depth encoding of their rows."""

    def __init__(
        self,
        num_phases,
        channels,
        embedding_channels,
        depth_channels,
        gradient_checkpointing,
        pyramid_min_size,
    ):
        super().__init__()
        widths = tuple(channels)
        self.gradient_checkpointing = gradient_checkpointing
        self.pyramid_min_size = pyramid_min_size
        self.depth_channels = depth_channels
        self.input = nn.Conv2d(2 * num_phases + depth_channels, widths[0], 3, padding=1)
        self.blocks = nn.ModuleList(
            CriticBlock(width, embedding_channels) for width in widths
        )
        self.downsample = nn.ModuleList(
            nn.Conv2d(narrow, wide, 3, stride=2, padding=1)
            for narrow, wide in zip(widths[:-1], widths[1:], strict=True)
        )
        self.output = nn.Linear(widths[-1], 1)
        self.time_embedding = SinusoidalEmbedding(embedding_channels)
        self.time_mlp = build_embedding_mlp(embedding_channels, embedding_channels)

    def forward(self, x_previous, x_current, time, depth=None):
        """depth [B, depth_channels, rows]: the encoding of each section row."""
        inputs = [x_previous, x_current]
        if self.depth_channels:
            if depth is None or depth.shape[1:] != (
                self.depth_channels,
                x_current.shape[-2],
            ):
                raise ValueError("side critics need the depth of every row.")
            inputs.append(
                depth.to(x_current)[..., None].expand(*depth.shape, x_current.shape[-1])
            )
        pair = torch.cat(inputs, dim=1)
        embedding = self.time_mlp(
            self.time_embedding(time.to(device=pair.device)).to(dtype=pair.dtype)
        )
        # One score per section size, full size first.
        return tuple(
            self._score_one_size(resized, embedding)
            for resized in self._build_pyramid(pair)
        )

    def _build_pyramid(self, pair):
        yield pair
        while min(pair.shape[-2:]) >= 2 * self.pyramid_min_size:
            pair = adaptive_pool(pair, tuple(size // 2 for size in pair.shape[-2:]))
            yield pair

    def _score_one_size(self, pair, embedding):
        x = self.input(pair)
        checkpointing = self.gradient_checkpointing and self.training
        for level, block in enumerate(self.blocks):
            x = run_block(block, x, embedding, checkpointing)
            if level < len(self.downsample):
                x = self.downsample[level](x)
        x = F.leaky_relu(x, NEGATIVE_SLOPE).mean(dim=(-2, -1))
        return self.output(x).squeeze(1)
