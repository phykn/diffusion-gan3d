"""What the denoiser reads besides x_t for each tile: the depth encoding of
its z rows, and for SR the coarse LR fractions on its grid."""

import math

import torch
import torch.nn.functional as F

from src.config.schema import DEPTH_FREQUENCIES
from src.data.depth import check_extent, encode_depth, voxel_depths
from src.data.resize import upsample_region


class DepthPlacement:
    """Where a generated volume sits in the coating: its top output row starts
    at source row `origin` of side images `extent` rows high. Rows beyond the
    coating take the depth of its nearest face."""

    def __init__(self, config, origin=0.0, extent=None):
        if extent is None:
            extent = config.data.depth_extent
        if extent is None:
            raise ValueError(
                "depth_extent is required: the training side images differ in height."
            )
        self.extent = check_extent(extent)
        if isinstance(origin, bool) or not isinstance(origin, (int, float)):
            raise ValueError("depth_origin must be a number (source pixels).")
        self.origin = float(origin)
        self.pixels_per_voxel = config.pixels_per_voxel
        self.frequencies = DEPTH_FREQUENCIES

    def row_depths(self, first, rows, device="cpu"):
        """Depths [rows] in [-1, 1] of `rows` voxel rows from output row
        `first` on (negative above the output)."""
        origin = self.origin + first * self.pixels_per_voxel
        depths = voxel_depths(rows, origin, self.pixels_per_voxel, self.extent, device)
        return depths[0]

    def encode(self, first, rows, device):
        """The depth encoding [1, 2F, rows] of those rows."""
        return encode_depth(
            self.row_depths(first, rows, device)[None], self.frequencies
        )

    def inside(self, first, rows, output_rows):
        """The part of those rows without a margin that reaches beyond the
        coating. Such a margin goes whole, so the U-Net can still halve the rows."""
        surface = math.ceil(-self.origin / self.pixels_per_voxel)
        substrate = math.floor((self.extent - self.origin) / self.pixels_per_voxel)
        start = 0 if first >= surface else max(-first, 0)
        stop = rows if first + rows <= substrate else min(rows, output_rows - first)
        return slice(start, stop)


class TileInputs:
    """Per tile: the z "rows" that the denoiser reads, their "depth" encoding
    [1, 2F, rows], and for SR their "coarse" fractions."""

    def __init__(self, config, plan, device, depth, low=None):
        self.device = device
        self.depth = depth
        self.margin = plan.margin
        self.output_rows = plan.output_shape[0]
        self.low = None
        if config.stage == "sr":
            self.scale = config.data.scale
            expected = tuple(size // self.scale for size in plan.output_shape)
            if low is None or low.ndim != 4 or tuple(low.shape[1:]) != expected:
                raise ValueError(f"LR fractions must have shape [C, {expected}].")
            side = plan.margin // self.scale
            low = low.detach().to("cpu", torch.float32)[None]
            # Outside the output the coarse input repeats its faces.
            self.low = F.pad(low, (side,) * 6, mode="replicate")

    def __call__(self, tile):
        first, count = tile.source[0].start - self.margin, tile.shape[0]
        # Training volumes end at the faces of the coating, so the denoiser gets
        # no margin rows beyond them; those would spoil the fractions inside.
        rows = self.depth.inside(first, count, self.output_rows)
        depth = self.depth.encode(first, count, self.device)
        inputs = {"rows": rows, "depth": depth[..., rows]}
        if self.low is not None:
            start = tuple(region.start for region in tile.source)
            coarse = upsample_region(self.low, start, tile.shape, self.scale)
            inputs["coarse"] = coarse[:, :, rows].to(self.device, torch.float32)
        return inputs
