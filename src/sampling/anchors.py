"""Anchor sections: checked, placed in the output volume, and cut per tile."""

from dataclasses import dataclass

import torch

from src.axes import AXES, AXIS_NAMES, PLANES
from src.data.phases import encode_phases

TOLERANCE = 1e-5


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
class PlacedAnchor:
    """An anchor in the coordinates of a region or tile."""

    values: torch.Tensor  # [K, h, w] in [-1, 1]
    axis: int
    index: int
    row: int
    col: int

    def crop(self, tile):
        """The part inside tile, in tile coordinates, or None."""
        across = tile.source[self.axis]
        if not across.start <= self.index < across.stop:
            return None
        rows, cols = (tile.source[axis] for axis in _plane_axes(self.axis))
        height, width = self.values.shape[-2:]
        top, left = max(self.row, rows.start), max(self.col, cols.start)
        bottom = min(self.row + height, rows.stop)
        right = min(self.col + width, cols.stop)
        if top >= bottom or left >= right:
            return None
        return PlacedAnchor(
            self.values[
                :,
                top - self.row : bottom - self.row,
                left - self.col : right - self.col,
            ],
            self.axis,
            self.index - across.start,
            top - rows.start,
            left - cols.start,
        )


def place_anchors(anchors, output_shape, num_phases, margin=0):
    """Check the anchors and place them in the output region with its margin."""
    placed = []
    for anchor in anchors:
        if not isinstance(anchor, PlaneAnchor):
            raise TypeError("anchors must be PlaneAnchor values.")
        if anchor.plane not in PLANES:
            raise ValueError(f"anchor.plane must be one of {', '.join(PLANES)}.")
        axis = PLANES.index(anchor.plane)
        # A bool would pass the range checks as 0 or 1.
        if type(anchor.at) is not int or not 0 <= anchor.at < output_shape[axis]:
            raise ValueError(
                f"anchor.at {anchor.at} is outside the volume: {AXIS_NAMES[axis]} runs "
                f"0..{output_shape[axis] - 1}."
            )
        values = _read_fractions(anchor.image, num_phases).mul(2).sub(1)
        plane_shape = tuple(output_shape[other] for other in _plane_axes(axis))
        row, col = _locate_image(anchor, values.shape[-2:], plane_shape)
        placed.append(
            PlacedAnchor(values, axis, anchor.at + margin, row + margin, col + margin)
        )
    return placed


def encode_anchors(placed, shape, device=None, *, check=False):
    """The anchor values [1, K, *shape] and which voxels they cover [1, 1, *shape];
    check raises where two anchors disagree."""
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
            if bool((covered & (difference > TOLERANCE)).any()):
                raise ValueError("anchor planes contain conflicting intersections.")
        current.copy_(torch.where(covered, current, values))
        covered.fill_(True)
    return image, mask


def _plane_axes(axis):
    """The two volume axes of the plane normal to axis: rows, then columns."""
    return tuple(other for other in AXES if other != axis)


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
        & ((image.sum(0) - 1).abs() < TOLERANCE).all()
    )
    if not is_valid:
        raise ValueError(
            "anchor phase fractions must be finite, non-negative and sum to one."
        )
    return image


def _locate_image(anchor, image_shape, plane_shape):
    """The anchor image's top-left (row, column) in its plane."""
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
    if not (0 <= row <= plane_shape[0] - height and 0 <= col <= plane_shape[1] - width):
        raise ValueError("anchor.position places the image outside the plane.")
    return row, col
