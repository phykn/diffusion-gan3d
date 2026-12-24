from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from src.device import adaptive_pool
from src.model.layers import SinusoidalEmbedding, build_embedding_mlp, run_block

NEGATIVE_SLOPE = 0.2


class Layers:
    """Runs the activations and convolutions of a critic. A critic update
    (src/train/critics.py) runs them its own way, and relies on the critic being
    piecewise linear in its images."""

    def activate(self, x):
        return F.leaky_relu(x, NEGATIVE_SLOPE)

    def convolve(self, convolution, x, shift=None):
        """The convolution of x, plus a shift [B, C] of its channels."""
        out = convolution(x)
        return out if shift is None else out + shift[..., None, None]


PLAIN = Layers()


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

    def forward(self, x, embedding, layers=PLAIN):
        shift = self.time(embedding)
        residual = layers.convolve(self.conv1, layers.activate(x), shift)
        return x + layers.convolve(self.conv2, layers.activate(residual))


class PairCritic2D(nn.Module):
    """Scores a pair of noisy sections (x_t, x_t+1) of one plane, at the full
    size and at halved sizes down to pyramid_min_size.

    Side planes are conditioned on the depth of their rows by projection
    (Miyato & Koyama 2018): the features see only the image, and depth enters
    in an inner product with each feature row. As input channels, depth drove
    the score and the critic missed one-voxel teeth along z."""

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
        self.input = nn.Conv2d(2 * num_phases, widths[0], 3, padding=1)
        self.blocks = nn.ModuleList(
            CriticBlock(width, embedding_channels) for width in widths
        )
        self.downsample = nn.ModuleList(
            nn.Conv2d(narrow, wide, 3, stride=2, padding=1)
            for narrow, wide in zip(widths[:-1], widths[1:], strict=True)
        )
        self.output = nn.Linear(widths[-1], 1)
        self.depth_projection = None
        if depth_channels:
            self.depth_projection = nn.Linear(depth_channels, widths[-1], bias=False)
            nn.init.zeros_(self.depth_projection.weight)
        self.time_embedding = SinusoidalEmbedding(embedding_channels)
        self.time_mlp = build_embedding_mlp(embedding_channels, embedding_channels)

    def forward(self, x_previous, x_current, depth, transition):
        """Scores [B] at every size, full size first. depth: the encoding
        [B, depth_channels, rows] of each section row, None for xy."""
        pair = torch.cat((x_previous, x_current), dim=1)
        return self.score(self.build_pyramid(pair), depth, transition)

    def build_pyramid(self, pair):
        pyramid = [pair]
        while min(pair.shape[-2:]) >= 2 * self.pyramid_min_size:
            pair = adaptive_pool(pair, tuple(size // 2 for size in pair.shape[-2:]))
            pyramid.append(pair)
        return pyramid

    def score(self, pyramid, depth, transition, layers=PLAIN):
        """The scores of one pair per size."""
        row_shape = (self.depth_channels, pyramid[0].shape[-2])
        if self.depth_channels and (depth is None or depth.shape[1:] != row_shape):
            raise ValueError("side critics need the depth of every row.")
        embedding = self.time_mlp(self.time_embedding(transition, len(pyramid[0])))
        return tuple(
            self._score_one_size(pair, embedding, depth, layers) for pair in pyramid
        )

    def _score_one_size(self, pair, embedding, depth, layers):
        x = layers.convolve(self.input, pair)
        # A critic update keeps its activations, so it has none to recompute.
        checkpointing = (
            self.gradient_checkpointing and self.training and layers is PLAIN
        )
        for level, block in enumerate(self.blocks):
            block = partial(block, layers=layers)
            x = run_block(block, x, embedding, checkpointing)
            if level < len(self.downsample):
                x = layers.convolve(self.downsample[level], x)
        rows = layers.activate(x).mean(-1)
        score = self.output(rows.mean(-1)).squeeze(1)
        if self.depth_channels:
            depth = adaptive_pool(depth[..., None], (rows.shape[-1], 1)).squeeze(-1)
            weights = self.depth_projection(depth.transpose(1, 2)).transpose(1, 2)
            score = score + (weights * rows).sum(1).mean(-1)
        return score
