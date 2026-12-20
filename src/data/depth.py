"""Depth in the coating: where a voxel row sits between the surface (top image
row, z = 0) and the substrate (bottom row), and its sine-cosine encoding.

Side images (xz, yz) hold one coating layer, surface up. Depth maps the source
rows of the image height to -1 (top) .. +1 (bottom) and stays at -1 and +1
beyond them.
"""

import math

import torch

from src.data.images import list_side_images


def measure_extent(planes):
    """The common height of the side images in source pixels, or None."""
    heights = {image.shape[0] for image in list_side_images(planes)}
    return heights.pop() if len(heights) == 1 else None


def check_extent(extent):
    if (
        isinstance(extent, bool)
        or not isinstance(extent, (int, float))
        or not math.isfinite(extent)
        or extent <= 0
    ):
        raise ValueError("depth_extent must be finite and positive (source pixels).")
    return float(extent)


def voxel_depths(rows, origins, pixels_per_voxel, extents, device):
    """Depths in [-1, 1] of `rows` voxel rows [B, rows] whose top face lies at
    source row `origins` of side images `extents` rows high."""
    origins = torch.as_tensor(origins, device=device, dtype=torch.float32)
    extents = torch.as_tensor(extents, device=device, dtype=torch.float32)
    centers = (torch.arange(rows, device=device) + 0.5) * pixels_per_voxel
    depths = (origins.reshape(-1, 1) + centers) / extents.reshape(-1, 1)
    return (2 * depths - 1).clamp(-1.0, 1.0)


def encode_depth(depths, frequencies):
    """sin and cos of pi k (d + 1) / 2, k = 1..frequencies: [B, 2F, rows].
    The lowest frequency spans the coating once, so no two depths coincide."""
    k = torch.arange(1, frequencies + 1, device=depths.device, dtype=depths.dtype)
    angles = (0.5 * math.pi) * (depths[:, None] + 1) * k[:, None]
    return torch.cat((angles.sin(), angles.cos()), 1)


def depth_channels(frequencies):
    return 2 * frequencies
