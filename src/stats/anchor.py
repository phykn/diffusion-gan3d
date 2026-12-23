"""How a generated volume continues from its anchor planes, measured between
neighbouring slices along the anchor axis."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class BoundaryQuality:
    """Share of voxels that change next to the anchor planes and elsewhere."""

    anchor_change: float
    ordinary_change: float
    change_ratio: float | None


@dataclass(frozen=True)
class SliceSmoothness:
    """How unevenly the slices change, and one-slice bumps, against a baseline
    without anchors. A ratio is None where the baseline is zero."""

    p95_ratio: float | None
    max_ratio: float | None
    reversal_rate: float
    baseline_reversal_rate: float
    reversal_ratio: float | None
    peak_anchor_distance: int | None


def measure_boundaries(vol, indices, axis):
    slices = vol.movedim(axis, 0)
    pair_count = len(slices) - 1
    near = {
        pair
        for index in indices
        for pair in (index - 1, index)
        if 0 <= pair < pair_count
    }
    changes = (slices[1:] != slices[:-1]).float()
    anchor_change = float(changes[sorted(near)].mean())
    ordinary_change = float(changes[sorted(set(range(pair_count)) - near)].mean())
    return BoundaryQuality(
        anchor_change, ordinary_change, _ratio(anchor_change, ordinary_change)
    )


def measure_distance_divergence(anchored, baseline, indices, axis):
    """Share of voxels that differ from the baseline by distance to the nearest
    anchor plane; None at a distance no slice has."""
    if not indices:
        return ()
    changes = (anchored != baseline).movedim(axis, 0).float().mean((1, 2))
    positions = torch.arange(len(changes))
    distances = (positions[:, None] - torch.tensor(indices)).abs().amin(1)
    result = [None] * len(changes)
    for distance in distances.unique().tolist():
        result[distance] = float(changes[distances == distance].mean())
    return tuple(result)


def measure_slice_smoothness(vol, indices, axis, baseline):
    slices, baseline = vol.movedim(axis, 0), baseline.movedim(axis, 0)
    acceleration = _acceleration(slices)
    baseline_acceleration = _acceleration(baseline)
    peak, position = acceleration.max(0)
    rate, baseline_rate = _reversal_rate(slices), _reversal_rate(baseline)
    return SliceSmoothness(
        p95_ratio=_ratio(_p95(acceleration), _p95(baseline_acceleration)),
        max_ratio=_ratio(float(peak), float(baseline_acceleration.max())),
        reversal_rate=rate,
        baseline_reversal_rate=baseline_rate,
        reversal_ratio=_ratio(rate, baseline_rate),
        peak_anchor_distance=min(
            (abs(int(position) + 1 - index) for index in indices), default=None
        ),
    )


def _acceleration(slices):
    """How much the share of changed voxels jumps from one slice pair to the next."""
    return (slices[1:] != slices[:-1]).float().mean((1, 2)).diff().abs()


def _p95(values):
    return float(torch.quantile(values, 0.95))


def _reversal_rate(slices):
    """Share of voxels that differ from both neighbours while those agree."""
    reversals = (slices[:-2] == slices[2:]) & (slices[1:-1] != slices[:-2])
    return float(reversals.float().mean())


def _ratio(value, baseline):
    return value / baseline if baseline > 0 else None
