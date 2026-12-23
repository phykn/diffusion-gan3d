"""The 2D sections of one training step: real crops, random sections of the
generated volumes, and the noisy pairs that the critics score."""

from dataclasses import dataclass
from typing import NamedTuple

import torch

from src.rng import randint


@dataclass(frozen=True)
class Sections:
    """Phase fractions [B, K, rows, columns] of one plane, and on the side
    planes, whose rows are z, the depth [B, rows] of each row."""

    images: torch.Tensor
    depths: torch.Tensor | None = None


class Pairs(NamedTuple):
    """Sections (x_t, x_t+1) of one plane, and on the side planes the depth
    encoding [B, DEPTH_CHANNELS, rows] of their rows."""

    previous: torch.Tensor
    current: torch.Tensor
    depth: torch.Tensor | None = None


def sample_sections(volumes, axis, count, generator):
    """count random sections normal to axis, the same ones of every volume
    [B, C, D, H, W], and the batch index of each."""
    dim = axis + 2
    batch, size = volumes[0].shape[0], volumes[0].shape[dim]
    choices = randint(batch * size, (count,), generator, volumes[0].device)
    owners = choices // size
    sections = tuple(
        volume.movedim(dim, 2)[owners, :, choices % size] for volume in volumes
    )
    return sections, owners
