"""Flips that keep the structure's statistics: x and y may be mirrored, z never
(it runs from the coating surface to the substrate)."""

import torch

from src.rng import rand


def flip_sections(sections, axis, generator):
    """Random flips of one plane's sections [N, C, rows, columns], the same per
    sample across `sections`: rows and columns for xy (axis 0), only columns
    for the side planes, whose rows are z."""
    sections = tuple(sections)
    count = sections[0].shape[0]
    device = sections[0].device
    flips = rand((count, 2), generator, device) < 0.5
    dims = (-1, -2) if axis == 0 else (-1,)
    result = []
    for values in sections:
        for index, dim in enumerate(dims):
            mask = flips[:, index].view(-1, *([1] * (values.ndim - 1)))
            values = torch.where(mask, values.flip(dim), values)
        result.append(values)
    return tuple(result)


def flip_volumes(volumes, generator):
    """Random y and x flips of volumes [N, C, z, y, x]."""
    return flip_sections((volumes,), 0, generator)[0]
