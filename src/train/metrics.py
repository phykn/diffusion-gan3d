import math

import numpy as np
import torch

from src.axes import AXIS_NAMES, PLANES, PORE_PHASE
from src.device import wide_dtype
from src.stats.sections import label_sections, section_errors
from src.stats.volume import spanning_fractions, tilt_balance


def write_metrics(writer, step, metrics):
    for tag, value in metrics.items():
        # Unavailable measurements remain visible as gaps at their recorded steps.
        if value is None:
            value = math.nan
        writer.add_scalar(tag, float(value), step)


@torch.no_grad()
def structure_metrics(probs, real):
    """structure/* tags of [B, K, D, H, W] predictions against real sections."""
    probs = probs.detach().float().cpu()
    labels = probs.argmax(1).numpy()
    return {
        **measure_percolation(labels, probs.shape[1]),
        **measure_tilt(labels, probs.shape[1]),
        **measure_sections(probs, real),
    }


def measure_percolation(labels, phases):
    """Spanning fraction of each phase along z/y/x."""
    metrics = {}
    for phase in range(phases):
        span, lower = [], []
        for volume in labels:
            mask = volume == phase
            total = max(int(mask.sum()), 1)
            span.append(spanning_fractions(mask))
            lower.append(
                [
                    float(mask.all(axis=axis).sum() * mask.shape[axis] / total)
                    for axis in range(3)
                ]
            )
        span = np.mean(span, axis=0)
        lower = np.mean(lower, axis=0)
        for axis, name in enumerate(AXIS_NAMES):
            prefix = f"structure/phase_{phase}/percolation"
            metrics[f"{prefix}_{name}"] = float(span[axis])
            metrics[f"{prefix}_lower_bound_{name}"] = float(lower[axis])
    return metrics


def measure_tilt(labels, phases):
    """Per-particle tilt sign of each solid phase; a mirror-symmetric structure
    stays near zero."""
    metrics = {}
    for phase in range(phases):
        if phase == PORE_PHASE:
            continue
        for name, stats in tilt_balance(labels, phase).items():
            metrics[f"structure/phase_{phase}/tilt_balance_{name}"] = stats["balance"]
    return metrics


def measure_sections(probs, real):
    """Section errors per plane against the real crops."""
    metrics = {}
    for axis, images in real.items():
        images = label_sections(images.detach().cpu())
        planes = probs.movedim(axis + 2, 1).flatten(0, 1)
        indices = torch.linspace(0, len(planes) - 1, len(images)).long()
        fake = label_sections(
            planes[indices][..., : images.shape[-2], : images.shape[-1]]
        )
        for name, value in section_errors(images, fake)._asdict().items():
            metrics[f"structure/{PLANES[axis]}/{name}"] = value
    return metrics


def materialize(scalars):
    """The scalars with each tensor turned into a Python number (one sync)."""
    keys = [key for key, value in scalars.items() if isinstance(value, torch.Tensor)]
    result = dict(scalars)
    if not keys:
        return result
    device = scalars[keys[0]].device
    dtype = wide_dtype(device)
    numbers = (
        torch.stack(
            [
                scalars[key].detach().to(device=device, dtype=dtype).reshape(())
                for key in keys
            ]
        )
        .cpu()
        .tolist()
    )
    for key, number in zip(keys, numbers, strict=True):
        kind = scalars[key].dtype
        if kind == torch.bool:
            result[key] = bool(number)
        else:
            result[key] = float(number) if kind.is_floating_point else int(number)
    return result
