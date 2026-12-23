"""The scalars of a training step and the structure/* tags."""

import math

import numpy as np
import torch

from src.axes import AXES, AXIS_NAMES, PLANES, PORE_PHASE
from src.device import wide_dtype
from src.stats.sections import label_sections, section_errors
from src.stats.volume import spanning_fractions, tilt_balance


def to_numbers(scalars):
    """The scalars with every tensor as a Python float, in one device sync."""
    tensors = {
        name: value
        for name, value in scalars.items()
        if isinstance(value, torch.Tensor)
    }
    dtype = wide_dtype(next(iter(tensors.values())).device)
    values = torch.stack([value.detach().to(dtype) for value in tensors.values()])
    return scalars | dict(zip(tensors, values.tolist(), strict=True))


def write_metrics(writer, step, metrics):
    for tag, value in metrics.items():
        # Unavailable measurements remain visible as gaps at their recorded steps.
        writer.add_scalar(tag, math.nan if value is None else value, step)


def structure_metrics(probs, real):
    """structure/* tags of generated volumes [B, K, D, H, W] against the real
    Sections of each axis."""
    probs = probs.detach().float().cpu()
    labels = probs.argmax(1).numpy()
    phases = range(probs.shape[1])
    metrics = {}
    for phase in phases:
        metrics |= _measure_percolation(labels, phase)
    for phase in phases:
        if phase != PORE_PHASE:
            metrics |= _measure_tilt(labels, phase)
    for axis, crops in real.items():
        metrics |= _measure_sections(probs, crops.images, axis)
    return metrics


def _measure_percolation(labels, phase):
    """Spanning fraction of a phase along z, y and x, and its lower bound: the
    share of straight lines through the volume inside the phase."""
    spans, straight = [], []
    for volume in labels:
        mask = volume == phase
        voxels = max(int(mask.sum()), 1)
        spans.append(spanning_fractions(mask))
        straight.append(
            [mask.all(axis).sum() * mask.shape[axis] / voxels for axis in AXES]
        )
    prefix = f"structure/phase_{phase}/percolation"
    metrics = {}
    for name, span, bound in zip(
        AXIS_NAMES, np.mean(spans, axis=0), np.mean(straight, axis=0), strict=True
    ):
        metrics[f"{prefix}_{name}"] = float(span)
        metrics[f"{prefix}_lower_bound_{name}"] = float(bound)
    return metrics


def _measure_tilt(labels, phase):
    """Per-particle tilt sign of a solid phase; a mirror-symmetric structure
    stays near zero."""
    return {
        f"structure/phase_{phase}/tilt_balance_{name}": stats["balance"]
        for name, stats in tilt_balance(labels, phase).items()
    }


def _measure_sections(probs, images, axis):
    """Section errors of one plane against as many real crops."""
    sections = probs.movedim(axis + 2, 1).flatten(0, 1)
    indices = torch.linspace(0, len(sections) - 1, len(images)).long()
    errors = section_errors(
        label_sections(images.cpu()), label_sections(sections[indices])
    )
    return {
        f"structure/{PLANES[axis]}/{name}": value
        for name, value in errors._asdict().items()
    }
