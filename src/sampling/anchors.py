"""Anchor sections: checked, placed in the output volume, and cut per tile."""

from dataclasses import dataclass

import torch

from src.axes import PLANES
from src.data.phases import encode_phases

CONFLICT_TOLERANCE = 1e-5


@dataclass(frozen=True)
class PlaneAnchor:
    """A known section of the LR volume.

    image: integer labels [H, W] or phase fractions [C, H, W] on the LR grid.
    plane: "xy", "xz" or "yz", the section at index `at` along its normal
    (z, y or x). position: its top-left (row, column) in the plane; None
    centers it. Coordinates are voxels of the whole output volume.
    """

    image: torch.Tensor
    plane: str = "xy"
    at: int = 0
    position: tuple | None = None


@dataclass(frozen=True)
class _PlacedAnchor:
    values: torch.Tensor  # [K, h, w] in [-1, 1]
    axis: int
    index: int
    row: int
    col: int

    @property
    def plane_axes(self):
        return tuple(axis for axis in range(3) if axis != self.axis)


def place_anchors(anchors, output_shape, num_phases, margin=0):
    placed = []
    for anchor in anchors:
        if not isinstance(anchor, PlaneAnchor):
            raise TypeError("anchors must be PlaneAnchor values.")
        if anchor.plane not in PLANES:
            raise ValueError(f"anchor.plane must be one of {', '.join(PLANES)}.")
        axis = PLANES.index(anchor.plane)
        normal = "zyx"[axis]
        # A bool would pass the range checks as 0 or 1.
        if type(anchor.at) is not int or not 0 <= anchor.at < output_shape[axis]:
            raise ValueError(
                f"anchor.at {anchor.at} is outside the volume: {normal} runs "
                f"0..{output_shape[axis] - 1}."
            )
        values = _read_fractions(anchor.image, num_phases).mul(2).sub(1)
        plane_axes = [other for other in range(3) if other != axis]
        plane_shape = tuple(output_shape[other] for other in plane_axes)
        row, col = _locate_image(anchor, values.shape[-2:], plane_shape)
        placed.append(
            _PlacedAnchor(values, axis, anchor.at + margin, row + margin, col + margin)
        )
    return placed


def encode_anchors(placed, shape, device=None, *, check=False):
    """The anchor values [1, K, *shape] and which voxels they cover."""
    num_phases = placed[0].values.shape[0]
    image = torch.zeros((1, num_phases, *shape), device=device)
    mask = torch.zeros((1, 1, *shape), device=device, dtype=torch.bool)
    for anchor in placed:
        height, width = anchor.values.shape[-2:]
        rows = slice(anchor.row, anchor.row + height)
        cols = slice(anchor.col, anchor.col + width)
        covered = mask.select(anchor.axis + 2, anchor.index)[:, :, rows, cols]
        current = image.select(anchor.axis + 2, anchor.index)[:, :, rows, cols]
        values = anchor.values.to(device)[None]
        if check:
            difference = (current - values).abs().amax(1, keepdim=True)
            if bool((covered & (difference > CONFLICT_TOLERANCE)).any()):
                raise ValueError("anchor planes contain conflicting intersections.")
        current.copy_(torch.where(covered, current, values))
        covered.fill_(True)
    return image, mask


def _read_fractions(image, num_phases):
    if not isinstance(image, torch.Tensor) or image.numel() == 0:
        raise ValueError("anchor.image must be a non-empty tensor.")
    if not image.dtype.is_floating_point:
        if image.ndim != 2:
            raise ValueError("anchor labels must have shape [H, W].")
        return encode_phases(image.detach().cpu()[None], num_phases)[0]
    if image.ndim != 3 or image.shape[0] != num_phases:
        raise ValueError("anchor phase fractions must have shape [C, H, W].")
    image = image.detach().to("cpu", torch.float32)
    is_valid = bool(
        torch.isfinite(image).all()
        & (image >= 0).all()
        & (image <= 1).all()
        & ((image.sum(0) - 1).abs() < 1e-5).all()
    )
    if not is_valid:
        raise ValueError(
            "anchor phase fractions must be finite, non-negative and sum to one."
        )
    return image


def _locate_image(anchor, image_shape, plane_shape):
    height, width = image_shape
    if height > plane_shape[0] or width > plane_shape[1]:
        raise ValueError(
            f"the anchor image is {height}x{width} voxels but the {anchor.plane} "
            f"plane of this volume is {plane_shape[0]}x{plane_shape[1]}; give a "
            "smaller image or a larger volume."
        )
    if anchor.position is None:
        return (plane_shape[0] - height) // 2, (plane_shape[1] - width) // 2
    position = tuple(anchor.position)
    if len(position) != 2 or any(type(value) is not int for value in position):
        raise ValueError("anchor.position must contain two integer coordinates.")
    row, col = position
    if (
        row < 0
        or col < 0
        or row + height > plane_shape[0]
        or col + width > plane_shape[1]
    ):
        raise ValueError("anchor.position places the image outside the plane.")
    return row, col


def crop_to_tile(anchor, tile):
    """The part of a placed anchor inside tile, in tile coordinates, or None."""
    across = tile.source[anchor.axis]
    if not across.start <= anchor.index < across.stop:
        return None
    rows, cols = (tile.source[axis] for axis in anchor.plane_axes)
    height, width = anchor.values.shape[-2:]
    top, left = max(anchor.row, rows.start), max(anchor.col, cols.start)
    bottom = min(anchor.row + height, rows.stop)
    right = min(anchor.col + width, cols.stop)
    if top >= bottom or left >= right:
        return None
    return _PlacedAnchor(
        anchor.values[
            :,
            top - anchor.row : bottom - anchor.row,
            left - anchor.col : right - anchor.col,
        ],
        anchor.axis,
        anchor.index - across.start,
        top - rows.start,
        left - cols.start,
    )
