import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class SinusoidalEmbedding(nn.Module):
    def __init__(self, channels):
        super().__init__()
        half = channels // 2
        steps = torch.arange(half, dtype=torch.float32)
        frequencies = torch.exp(-math.log(10_000.0) * steps / (half - 1))
        self.register_buffer("frequencies", frequencies, persistent=False)

    def forward(self, transition, batch):
        """The encoding [batch, channels] of one transition index."""
        angles = self.frequencies * transition
        return torch.cat((angles.cos(), angles.sin())).repeat(batch, 1)


def build_embedding_mlp(in_channels, channels):
    return nn.Sequential(
        nn.Linear(in_channels, channels),
        nn.SiLU(),
        nn.Linear(channels, channels),
    )


def run_block(block, x, embedding, checkpointing):
    if checkpointing and torch.is_grad_enabled():
        return checkpoint(block, x, embedding, use_reentrant=False)
    return block(x, embedding)
