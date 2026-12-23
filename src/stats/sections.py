"""Statistics of 2D sections and the errors between two sets of them."""

from typing import NamedTuple

import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn.functional as F

LONGEST_LAG = 16
# Sections per plane that stand for a set of volumes: a fixed number bounds the
# cost, and it is twice the real crops of the training score.
PICKED_SECTIONS = 128


class SectionStatistics(NamedTuple):
    two_point: list
    chords: list
    clusters: tuple


class SectionErrors(NamedTuple):
    two_point_mae: float
    chord_tv: float
    cluster_error: float


def label_sections(sections):
    """One-hot sections; random tie-breaking keeps exact ties of area-downsampled
    crops, such as 0.5/0.5, from all going to the lowest phase."""
    generator = torch.Generator().manual_seed(0)
    noise = torch.rand(sections.shape, generator=generator) * 1e-3
    return _one_hot((sections.float() + noise).argmax(1), sections.shape[1])


def pick_sections(volumes, axis, phases):
    """One-hot sections normal to axis, evenly spaced over all volumes' slices."""
    depth = volumes[0].shape[axis]
    total = len(volumes) * depth
    count = min(PICKED_SECTIONS, total)
    indices = torch.linspace(0, total - 1, count).round().long().tolist()
    labels = torch.stack(
        [volumes[index // depth].select(axis, index % depth) for index in indices]
    )
    return _one_hot(labels.long(), phases)


def section_statistics(sections):
    phases = sections.shape[1]
    labels = sections.argmax(1).numpy()
    return SectionStatistics(
        two_point(sections),
        _chord_distributions(labels, phases),
        _cluster_statistics(labels, phases),
    )


def two_point(probs):
    """Per in-plane axis, S2 per phase and lag of [B, K, H, W] sections: [K, L]."""
    values = []
    mean = probs.mean((0, 2, 3))
    for axis in (-2, -1):
        curve = [mean]
        for lag in range(1, min(LONGEST_LAG + 1, probs.shape[axis])):
            length = probs.shape[axis] - lag
            left = probs.narrow(axis, 0, length)
            right = probs.narrow(axis, lag, length)
            curve.append((left * right).mean((0, 2, 3)))
        values.append(torch.stack(curve, -1))
    return values


def compare_sections(real, fake):
    """The errors between two sets' section_statistics."""
    two_point_mae = float(
        torch.cat(
            [(a - b).abs().flatten() for a, b in zip(real.two_point, fake.two_point)]
        ).mean()
    )
    chord_tv = float(
        np.mean(
            [
                np.abs(a - b).sum(-1).mean() * 0.5
                for a, b in zip(real.chords, fake.chords)
            ]
        )
    )
    # Gap relative to the mean of both sides: bounded at 2 when one side lacks a
    # phase, and 0 when neither has it.
    gaps = []
    for a, b in zip(real.clusters, fake.clusters):
        mean = (a + b) / 2
        gaps.append(
            np.divide(np.abs(a - b), mean, out=np.zeros_like(mean), where=mean > 0)
        )
    return SectionErrors(two_point_mae, chord_tv, float(np.mean(gaps)))


def section_errors(real, fake):
    return compare_sections(section_statistics(real), section_statistics(fake))


def half_split_errors(sections):
    """Errors between the even and odd halves of real sections: the data's own
    sampling noise, which puts every error on one scale."""
    return section_errors(sections[0::2], sections[1::2])


def structure_score(errors, noise):
    """Mean of the errors, each over the real data's own error."""
    ratios = [e / max(n, 1e-6) for e, n in zip(errors, noise, strict=True)]
    return float(np.mean(ratios))


def _one_hot(labels, phases):
    return F.one_hot(labels, phases).movedim(-1, 1).float()


def _chord_distributions(labels, phases):
    """Per in-plane axis, the share of each chord length per phase: [K, L]."""
    result = []
    for axis in (-2, -1):
        lines = np.moveaxis(labels, axis, -1).reshape(-1, labels.shape[axis])
        curves = []
        for phase in range(phases):
            binary = np.pad(lines == phase, ((0, 0), (1, 1))).astype(np.int8)
            change = np.diff(binary, axis=1)
            starts = np.where(change == 1)[1]
            ends = np.where(change == -1)[1]
            counts = np.bincount(ends - starts, minlength=lines.shape[-1] + 1)[1:]
            curves.append(counts / max(counts.sum(), 1))
        result.append(np.stack(curves))
    return result


def _cluster_statistics(labels, phases):
    """Per phase: 4-connected clusters per pixel and mean cluster area, which
    tell merged pores and fragmented solid apart where two-point and chords match."""
    pixels = labels.size
    density, area = np.zeros(phases), np.zeros(phases)
    for phase in range(phases):
        mask = labels == phase
        count = sum(ndi.label(section)[1] for section in mask)
        density[phase] = count / pixels
        area[phase] = mask.sum() / max(count, 1)
    return density, area
