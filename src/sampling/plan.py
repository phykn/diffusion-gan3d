"""How a volume is cut into overlapping tiles."""

import math
from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise, product

import torch

from src.sampling.checks import check_non_negative, parse_shape


@dataclass(frozen=True)
class Tile:
    # The denoiser reads `source`; the tile alone writes the result of `target`.
    source: tuple
    target: tuple
    # Overlap with the tile before and after it, per axis.
    blend_widths: tuple

    @property
    def shape(self):
        return tuple(region.stop - region.start for region in self.source)


@dataclass(frozen=True)
class TilePlan:
    # All in (z, y, x). The region is the output plus `margin` on every face.
    output_shape: tuple
    margin: int
    overlap: int
    tile_shape: tuple
    region_shape: tuple
    # Per axis: where each tile starts, and where two neighbours meet.
    tile_starts: tuple
    seams: tuple

    @property
    def tiles_per_axis(self):
        return tuple(len(starts) for starts in self.tile_starts)

    @property
    def tile_count(self):
        return math.prod(self.tiles_per_axis)

    # Built on first use, so counting the tiles of a huge request stays cheap.
    @cached_property
    def tiles(self):
        # z varies slowest: the sampler finishes one z layer of tiles at a time.
        return tuple(
            Tile(*zip(*parts)) for parts in product(*map(self._axis_parts, range(3)))
        )

    @property
    def output_seams(self):
        """The seams inside the output, in output coordinates."""
        return tuple(
            tuple(seam - self.margin for seam in seams if 0 < seam - self.margin < size)
            for seams, size in zip(self.seams, self.output_shape, strict=True)
        )

    def _axis_parts(self, axis):
        """(source, target, blend widths) of each tile along one axis."""
        starts, edge = self.tile_starts[axis], self.tile_shape[axis]
        bounds = (0, *self.seams[axis], self.region_shape[axis])
        last = len(starts) - 1
        return [
            (
                slice(start, start + edge),
                slice(bounds[index], bounds[index + 1]),
                (self.overlap if index else 0, self.overlap if index < last else 0),
            )
            for index, start in enumerate(starts)
        ]


def choose_margin(config):
    """Voxels generated around the output and cut off again: one cell of the
    coarsest U-Net level for LR, at least 8 in whole LR cells for SR."""
    if config.stage == "sr":
        return math.lcm(8, config.data.scale)
    return 2 ** (len(config.model.generator.channels) - 1)


def make_plan(output_shape, patch, margin, overlap):
    """Tiles of edge patch + 2 margin (at most the region) that cover the
    output and a margin around it, sharing overlap voxels with each neighbour."""
    output_shape = parse_shape(output_shape, "output shape")
    patch = parse_shape(patch, "patch")
    check_non_negative(overlap, "overlap")
    region_shape = tuple(size + 2 * margin for size in output_shape)
    tile_shape = tuple(
        min(size + 2 * margin, region)
        for size, region in zip(patch, region_shape, strict=True)
    )
    for edge, region in zip(tile_shape, region_shape, strict=True):
        if region > edge and not 2 * overlap < edge:
            raise ValueError("overlap must satisfy 0 <= 2 * overlap < tile edge.")
    tile_starts = tuple(
        _list_starts(region, edge, edge - 2 * overlap)
        for region, edge in zip(region_shape, tile_shape, strict=True)
    )
    seams = tuple(
        tuple((left + edge + right) // 2 for left, right in pairwise(starts))
        for starts, edge in zip(tile_starts, tile_shape, strict=True)
    )
    return TilePlan(
        output_shape=output_shape,
        margin=margin,
        overlap=overlap,
        tile_shape=tile_shape,
        region_shape=region_shape,
        tile_starts=tile_starts,
        seams=seams,
    )


def build_tile_window(tile, overlap, device):
    """The blend weight [1, 1, *tile] of a tile's voxels."""
    z, y, x = (
        _build_axis_window(length, overlap, before, after, device)
        for length, (before, after) in zip(tile.shape, tile.blend_widths, strict=True)
    )
    return z.view(1, 1, -1, 1, 1) * y.view(1, 1, 1, -1, 1) * x.view(1, 1, 1, 1, -1)


def _list_starts(region, edge, stride):
    if region == edge:
        return (0,)
    last = region - edge
    return (*range(0, last, stride), last)


def _build_axis_window(length, overlap, before, after, device):
    # 1 inside the tile, a sin^2 ramp over the overlap toward each neighbour.
    window = torch.ones(length, device=device, dtype=torch.float32)
    if not overlap:
        return window
    positions = torch.arange(overlap, device=device, dtype=torch.float32)
    ramp = torch.sin(positions * (math.pi / (2 * overlap))).square()
    # A blend width is 0 or the whole overlap.
    if before:
        window[:before] = ramp
    if after:
        window[-after:] = ramp.flip(0)
    return window
