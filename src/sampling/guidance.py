"""DPS guidance (Chung et al. 2023) of LR generation toward anchor sections
and target phase fractions. The denoiser never sees either: every step moves
the noisy state down the gradient of the prediction's error."""

import math
from dataclasses import dataclass
from typing import Annotated, Literal

import torch
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.axes import PLANES
from src.data.phases import encode_phases

CONFLICT_TOLERANCE = 1e-5
SUM_TOLERANCE = 1e-6
SMALLEST_ERROR = 1e-8
Number = Annotated[float, Field(strict=True)]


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


class ProfileSpec(BaseModel):
    """Phase fractions over depth: points (depth, fractions) with depth 0 at
    the coating surface and 1 at the substrate, joined linearly or held
    constant up to the next point."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    interpolation: Literal["linear", "constant"] = "linear"
    points: tuple[tuple[Number, tuple[Number, ...]], ...] = Field(min_length=1)


class FractionTarget:
    """Target phase fractions of each z row: one vector for the whole volume
    (`fractions`) or a depth profile (`profile`, see ProfileSpec)."""

    def __init__(self, num_phases, fractions=None, profile=None):
        if fractions is not None and profile is not None:
            raise ValueError("give fractions or profile, not both.")
        if fractions is not None:
            values = check_fractions(fractions, num_phases, "fractions")
            self.positions = torch.zeros(1, dtype=torch.float64)
            self.values = values[None]
            self.interpolation = "constant"
        else:
            try:
                spec = ProfileSpec.model_validate(profile)
            except ValidationError as error:
                problem = error.errors()[0]
                place = ".".join(map(str, problem["loc"]))
                raise ValueError(f"profile {place}: {problem['msg']}") from None
            positions = torch.tensor([p for p, _ in spec.points], dtype=torch.float64)
            if (positions < 0).any() or (positions > 1).any():
                raise ValueError("profile depths must lie in [0, 1].")
            if (positions.diff() <= 0).any():
                raise ValueError("profile depths must increase.")
            self.positions = positions
            self.values = torch.stack(
                [
                    check_fractions(values, num_phases, "profile fractions")
                    for _, values in spec.points
                ]
            )
            self.interpolation = spec.interpolation

    def rows(self, depths):
        """Target fractions [K, rows] at row depths in [-1, 1]."""
        position = ((depths.double().cpu() + 1) * 0.5).clamp(0, 1)
        index = torch.searchsorted(self.positions, position, right=True) - 1
        lower = index.clamp(0, len(self.positions) - 1)
        values = self.values[lower]
        if self.interpolation == "linear" and len(self.positions) > 1:
            upper = (index + 1).clamp(max=len(self.positions) - 1)
            span = (self.positions[upper] - self.positions[lower]).clamp_min(1e-12)
            weight = ((position - self.positions[lower]) / span).clamp(0, 1)
            values = values + weight[:, None] * (self.values[upper] - values)
        return values.T.float()


def check_fractions(values, num_phases, name):
    values = torch.as_tensor(values, dtype=torch.float64)
    if values.shape != (num_phases,):
        raise ValueError(f"{name} must have {num_phases} entries.")
    if (
        not bool(torch.isfinite(values).all())
        or (values < 0).any()
        or (values > 1).any()
    ):
        raise ValueError(f"{name} must lie in [0, 1].")
    if abs(float(values.sum()) - 1) > SUM_TOLERANCE:
        raise ValueError(f"{name} must sum to 1.")
    return values


def check_guidance(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError("guidance must be finite and non-negative.")
    return float(value)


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


@dataclass(frozen=True)
class TileGuide:
    """One tile's DPS step. Each error is divided by its RMS, so the step
    keeps its size however large the anchor or how far off the fractions;
    the fraction step also shrinks with the noise, to act mostly early."""

    strength: float
    noise_level: float
    image: torch.Tensor | None = None  # [1, K, *tile] anchor values
    mask: torch.Tensor | None = None  # [1, 1, *tile] anchored voxels
    target: torch.Tensor | None = None  # [K, rows] target fractions

    def __call__(self, predictor, noisy, time, latent, inputs):
        with torch.enable_grad():
            state = noisy.detach().requires_grad_(True)
            prediction = predictor(state, time, latent, **inputs)
            loss = prediction.new_zeros((), dtype=torch.float32)
            if self.image is not None:
                error = (prediction - self.image).square().mul(self.mask).sum()
                rms = (error.detach() / self.mask.sum()).sqrt()
                loss = loss + error / rms.clamp_min(SMALLEST_ERROR)
            if self.target is not None:
                fractions = (prediction[0] + 1).mul(0.5).mean((-2, -1))
                # Per voxel row: the gradient on a voxel is its row's error.
                area = prediction.shape[-2] * prediction.shape[-1]
                error = area * (fractions - self.target).square().sum()
                rms = ((fractions - self.target).detach().square().mean()).sqrt()
                loss = loss + self.noise_level * error / rms.clamp_min(SMALLEST_ERROR)
            (gradient,) = torch.autograd.grad(loss, state)
        return prediction.detach(), gradient * self.strength


class Guidance:
    """The DPS guide of each tile of a plan, or None where nothing guides it."""

    def __init__(
        self,
        plan,
        num_phases,
        strength,
        device,
        diffusion,
        anchors=(),
        target=None,
        depth=None,
    ):
        self.strength = check_guidance(strength)
        self.device = device
        self.noise_std = diffusion.noise_std.cpu()
        self.target = target
        self.depth = depth
        self.margin = plan.margin
        placed = place_anchors(anchors, plan.output_shape, num_phases, plan.margin)
        self.anchors_per_tile = []
        for tile in plan.tiles:
            in_tile = [
                cropped
                for cropped in (_crop_to_tile(anchor, tile) for anchor in placed)
                if cropped is not None
            ]
            # Every voxel lies in some tile, so checking each tile checks all.
            if in_tile:
                encode_anchors(in_tile, tile.shape, check=True)
            self.anchors_per_tile.append(in_tile)

    @property
    def is_active(self):
        return self.strength > 0 and (
            self.target is not None or any(self.anchors_per_tile)
        )

    def __call__(self, index, tile, transition):
        if not self.is_active:
            return None
        in_tile = self.anchors_per_tile[index]
        if not in_tile and self.target is None:
            return None
        image = mask = target = None
        if in_tile:
            image, mask = encode_anchors(in_tile, tile.shape, self.device)
        if self.target is not None:
            rows = tile.source[0]
            first = rows.start - self.margin
            depths = self.depth.row_depths(first, rows.stop - rows.start)
            target = self.target.rows(depths).to(self.device)
        # noise_std[t + 1] is the noise of x_t+1, the state this step reads.
        noise_level = float(self.noise_std[transition + 1])
        return TileGuide(self.strength, noise_level, image, mask, target)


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


def _crop_to_tile(anchor, tile):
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
