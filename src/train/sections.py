"""Real crops and section pairs of one step, and random sections of volumes."""

from dataclasses import dataclass

import torch

from src.rng import randint


@dataclass
class RealCrops:
    """Real sections of one plane for one step, on the training device."""

    images: torch.Tensor  # [B, K, p, p] phase fractions
    depths: torch.Tensor | None = None  # [B, p] row depths (side planes)
    origins: torch.Tensor | None = None  # [B] source row of the crop top
    extents: torch.Tensor | None = None  # [B] source image heights


@dataclass
class Pairs:
    """Sections (x_t, x_t+1) of one plane, with the depth of their rows."""

    previous: torch.Tensor
    current: torch.Tensor
    depth: torch.Tensor | None = None  # [B, 2F, rows] encoded (side planes)


def sample_sections(volumes, axis, count, generator):
    """count random sections normal to axis, the same ones of every volume
    [B, C, D, H, W], and the batch index of each."""
    dim = axis + 2
    batch, size = volumes[0].shape[0], volumes[0].shape[dim]
    choices = randint(batch * size, (count,), generator, volumes[0].device)
    owners = choices // size
    indices = (owners, slice(None), choices % size)
    return tuple(volume.movedim(dim, 2)[indices] for volume in volumes), owners
