"""Flips that keep the structure's statistics: x and y may be mirrored, z never
(it runs from the coating surface to the substrate)."""

import torch

from src.rng import rand


def flip_sections(sections, axis, generator):
    """Random flips of one plane's sections [N, C, rows, columns], the same per
    sample for every tensor of the tuple `sections`: rows and columns for xy
    (axis 0), only columns for the side planes, whose rows are z."""
    first = sections[0]
    flips = rand((len(first), 2), generator, first.device) < 0.5
    dims = (-1, -2) if axis == 0 else (-1,)
    for dim, flip in zip(dims, flips.unbind(1)):
        flip = flip.view(-1, *(1,) * (first.ndim - 1))
        sections = tuple(torch.where(flip, x.flip(dim), x) for x in sections)
    return sections


def flip_volumes(volumes, generator):
    """Random y and x flips of volumes [N, C, z, y, x]."""
    return flip_sections((volumes,), 0, generator)[0]
