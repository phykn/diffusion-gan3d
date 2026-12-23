"""Anchor experiments on the LR model: the center plane of a known volume, a
crop of the training image, and growing numbers of planes of a known volume."""

from typing import NamedTuple

import torch
import torch.nn.functional as F

from paper.scripts.common import cached
from src.api import PlaneAnchor
from src.axes import PLANES
from src.stats.anchor import measure_boundaries, measure_slice_smoothness
from src.stats.sections import label_sections

# Reference volumes use other seeds than the volumes compared with them.
REFERENCE_OFFSET = 1000
DISTANCES = (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32)


class Budget(NamedTuple):
    anchor_seeds: tuple[int, ...]
    coverage_seeds: tuple[int, ...]
    coverage_counts: tuple[int, ...]
    # (left, top) of the training-image crop used as the external anchor.
    external_crop: tuple[int, int]


FULL = Budget(tuple(range(8)), tuple(range(4)), (0, 1, 2, 4, 8, 16, 32, 64), (281, 58))
SMOKE = Budget((0,), (0,), (0, 1), (0, 0))


def anchor_experiments(api, source, budget, cache, reuse):
    """Measures of the three experiments; source is the training image."""
    internal = cached(
        cache / "anchor-internal.pt", reuse, lambda: sample_internal(api, budget)
    )
    external = cached(
        cache / "anchor-external.pt",
        reuse,
        lambda: sample_external(api, budget, source),
    )
    coverage = cached(
        cache / "anchor-coverage.pt", reuse, lambda: sample_coverage(api, budget)
    )
    print("anchor volumes ready")
    return {
        "internal": [measure_internal(row) for row in internal],
        "external": [
            {"seed": row["seed"], "index": row["index"]}
            | measure_plane(row, external["plane"], 0, row["index"])
            for row in external["rows"]
        ],
        "coverage": [measure_coverage(row) for row in coverage],
    }


def sample_internal(api, budget):
    center = api.lr_size // 2
    rows = []
    for seed in budget.anchor_seeds:
        reference = api.generate(seed=REFERENCE_OFFSET + seed)
        for axis, name in enumerate(PLANES):
            plane = reference.movedim(axis, 0)[center]
            row = {"seed": seed, "axis": axis, "reference": reference}
            rows.append(row | sample_pair(api, seed, plane, name, center))
    return rows


def sample_external(api, budget, source):
    left, top = budget.external_crop
    size = api.sr_size
    crop = torch.tensor(source[top : top + size, left : left + size]).long()
    sections = label_sections(api.prepare_image(crop)[None])
    plane = sections[0].argmax(0).to(torch.uint8)
    rows = [
        {"seed": seed, "index": index} | sample_pair(api, seed, plane, "xy", index)
        for seed in budget.anchor_seeds
        for index in (api.lr_size // 2, 0)
    ]
    return {"crop": [left, top], "plane": plane, "rows": rows}


def sample_coverage(api, budget):
    order = nested_plane_order(api.lr_size)
    rows = []
    for seed in budget.coverage_seeds:
        reference = api.generate(seed=REFERENCE_OFFSET + seed)
        for count in budget.coverage_counts:
            indices = list(order[:count])
            anchors = [
                PlaneAnchor(reference[index], plane="xy", at=index) for index in indices
            ]
            rows.append(
                {
                    "seed": seed,
                    "count": count,
                    "indices": indices,
                    "reference": reference,
                    "volume": api.generate(anchors, seed=seed),
                }
            )
    return rows


def sample_pair(api, seed, image, plane, index):
    """An anchored volume and the one its noise gives without the anchor."""
    anchor = PlaneAnchor(image, plane=plane, at=index)
    return {
        "anchored": api.generate((anchor,), seed=seed),
        "baseline": api.generate(seed=seed),
    }


def nested_plane_order(size):
    """Farthest-point plane order, so every prefix covers the volume broadly."""
    order = [size // 2]
    remaining = set(range(size)) - set(order)
    while remaining:
        choice = max(
            remaining,
            key=lambda index: (
                min(abs(index - prior) for prior in order),
                -abs(index - (size - 1) / 2),
                -index,
            ),
        )
        order.append(choice)
        remaining.remove(choice)
    return tuple(order)


def measure_internal(row):
    axis, reference = row["axis"], row["reference"].movedim(row["axis"], 0)
    center = len(reference) // 2
    metrics = measure_plane(row, reference[center], axis, center)
    anchored, baseline = (row[key].movedim(axis, 0) for key in ("anchored", "baseline"))
    metrics["reference"] = {
        distance: {
            "anchored": agreement(anchored[rows], reference[rows]),
            "baseline": agreement(baseline[rows], reference[rows]),
        }
        for distance, rows in slices_by_distance(len(reference), center)
    }
    return {"seed": row["seed"], "axis": axis} | metrics


def measure_plane(row, plane, axis, index):
    """How one anchored plane is met, against a same-noise baseline."""
    anchored, baseline = row["anchored"], row["baseline"]
    got, base = anchored.movedim(axis, 0), baseline.movedim(axis, 0)
    boundary = measure_boundaries(anchored, (index,), axis)
    base_boundary = measure_boundaries(baseline, (index,), axis)
    smoothness = measure_slice_smoothness(anchored, (index,), axis, baseline)
    return {
        "exact": agreement(got[index], plane),
        "exact_baseline": agreement(base[index], plane),
        "pool4": pool_similarity(got[index], plane),
        "pool4_baseline": pool_similarity(base[index], plane),
        "first_change_ratio": boundary.change_ratio,
        "first_change_ratio_baseline": base_boundary.change_ratio,
        "p95_flicker_ratio": smoothness.p95_ratio,
        "max_flicker_ratio": smoothness.max_ratio,
        "divergence": {
            distance: float((got[rows] != base[rows]).float().mean())
            for distance, rows in slices_by_distance(len(got), index)
        },
    }


def measure_coverage(row):
    volume, reference, indices = row["volume"], row["reference"], row["indices"]
    free = torch.ones(len(volume), dtype=torch.bool)
    free[indices] = False
    return {
        "seed": row["seed"],
        "count": row["count"],
        "whole": agreement(volume, reference),
        "anchored_planes": agreement(volume[indices], reference[indices])
        if indices
        else None,
        "free_planes": agreement(volume[free], reference[free]) if free.any() else None,
    }


def slices_by_distance(size, index):
    """(distance, slices at it) for every distance in DISTANCES that occurs."""
    distances = (torch.arange(size) - index).abs()
    for distance in DISTANCES:
        rows = distances == distance
        if rows.any():
            yield distance, rows


def agreement(labels, target):
    return float((labels == target).float().mean())


def pool_similarity(first, second):
    """One minus the mean total variation of 4x4-cell phase fractions."""

    def fractions(labels):
        onehot = F.one_hot(labels.long(), 2).movedim(-1, 0).float()
        return F.avg_pool2d(onehot[None], 4)[0]

    return float(1 - 0.5 * (fractions(first) - fractions(second)).abs().sum(0).mean())
