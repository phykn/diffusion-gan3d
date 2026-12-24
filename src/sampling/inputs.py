"""What the denoiser reads besides x_t for each tile: the depth encoding of
its z rows, and for SR the coarse LR fractions on its grid."""

import math

import torch
import torch.nn.functional as F

from src.data.depth import encode_depth, voxel_depths
from src.data.resize import upsample_region
from src.sampling.checks import is_finite_number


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
        if not is_finite_number(extent) or extent <= 0:
            raise ValueError(
                "depth_extent must be finite and positive (source pixels)."
            )
        if not is_finite_number(origin):
            raise ValueError("depth_origin must be finite (source pixels).")
        self.extent = float(extent)
        self.origin = float(origin)
        self.pixels_per_voxel = config.pixels_per_voxel

    def row_depths(self, first, rows, device="cpu"):
        """Depths [1, rows] in [-1, 1] of `rows` voxel rows from output row
        `first` on (negative above the output)."""
        origin = self.origin + first * self.pixels_per_voxel
        return voxel_depths(rows, origin, self.pixels_per_voxel, self.extent, device)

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
    [1, DEPTH_CHANNELS, rows], and for SR their "coarse" fractions."""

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
        depth = encode_depth(self.depth.row_depths(first, count, self.device))
        inputs = {"rows": rows, "depth": depth[..., rows]}
        if self.low is not None:
            start = tuple(region.start for region in tile.source)
            coarse = upsample_region(
                self.low, start, tile.shape, self.scale, self.device
            )
            inputs["coarse"] = coarse[:, :, rows]
        return inputs
