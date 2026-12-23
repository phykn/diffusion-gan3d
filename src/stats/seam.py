import math
from dataclasses import dataclass

import numpy as np
import torch

INTERIOR_PAIRS = 64
LARGEST_EDGE = 512


@dataclass(frozen=True)
class SeamQuality:
    """Worst slice pair near a tile seam against the pairs away from seams, per
    axis; None for an axis without seams."""

    # Total variation between the label transitions of both.
    transition_tv: tuple[float | None, ...]
    # Largest gap in the share of a phase that continues into the next slice.
    continuation_delta: tuple[float | None, ...]


def measure_seams(vol, seams, band_size, num_phases):
    width = max(1, min(band_size, 4))
    results = [
        _measure_axis(vol.movedim(axis, 0), positions, width, num_phases)
        for axis, positions in enumerate(seams)
    ]
    return SeamQuality(*zip(*results))


def _measure_axis(slices, seams, width, num_phases):
    pair_count = len(slices) - 1
    near = {
        index
        for seam in seams
        for index in range(max(0, seam - width), min(pair_count, seam + width))
    }
    away = sorted(set(range(pair_count)) - near)
    if not near or not away:
        return None, None
    if len(away) > INTERIOR_PAIRS:
        chosen = np.linspace(0, len(away) - 1, num=INTERIOR_PAIRS, dtype=int)
        away = [away[index] for index in chosen]
    stride = math.ceil(max(slices.shape[1:]) / LARGEST_EDGE)
    slices = slices[:, ::stride, ::stride]

    def count(index):
        return _transition_counts(slices[index], slices[index + 1], num_phases)

    interior = sum(count(index) for index in away)
    seam_counts = [count(index) for index in sorted(near)]
    deltas = [_continuation_delta(counts, interior) for counts in seam_counts]
    return (
        max(_transition_tv(counts, interior) for counts in seam_counts),
        max((delta for delta in deltas if delta is not None), default=None),
    )


def _transition_counts(previous, current, num_phases):
    """How often phase i (row) is followed by phase j (column)."""
    pairs = previous.flatten().long() * num_phases + current.flatten().long()
    counts = torch.bincount(pairs, minlength=num_phases**2)
    return counts.view(num_phases, num_phases).double()


def _transition_tv(first, second):
    return float(0.5 * (first / first.sum() - second / second.sum()).abs().sum())


def _continuation_delta(first, second):
    first_totals, second_totals = first.sum(1), second.sum(1)
    in_both = (first_totals > 0) & (second_totals > 0)
    if not in_both.any():
        return None
    gaps = first.diagonal() / first_totals - second.diagonal() / second_totals
    return float(gaps[in_both].abs().max())
