"""DPS guidance (Chung et al. 2023) of LR generation toward anchor sections
and target phase fractions. The denoiser never sees either: every step moves
the noisy state down the gradient of the prediction's error."""

import math
from dataclasses import dataclass

import torch

from src.sampling.anchors import crop_to_tile, encode_anchors, place_anchors

SMALLEST_ERROR = 1e-8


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
                rows = inputs["rows"]
                target = self.target[:, rows]
                fractions = (prediction[0, :, rows] + 1).mul(0.5).mean((-2, -1))
                # Per voxel row: the gradient on a voxel is its row's error.
                area = prediction.shape[-2] * prediction.shape[-1]
                error = area * (fractions - target).square().sum()
                rms = ((fractions - target).detach().square().mean()).sqrt()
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
                for cropped in (crop_to_tile(anchor, tile) for anchor in placed)
                if cropped is not None
            ]
            # Every voxel lies in some tile, so checking each tile checks all.
            if in_tile:
                encode_anchors(in_tile, tile.shape, check=True)
            self.anchors_per_tile.append(in_tile)

    @property
    def has_anchors(self):
        return self.strength > 0 and any(self.anchors_per_tile)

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
