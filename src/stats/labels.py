"""Statistics of integer label volumes."""

import torch


def phase_fractions(labels, num_phases):
    """The share of each phase in a label volume (D, H, W)."""
    labels = torch.as_tensor(labels)
    if labels.min() < 0 or labels.max() >= num_phases:
        raise ValueError(
            f"labels must contain integer phases from 0 to {num_phases - 1}."
        )
    counts = torch.zeros(num_phases, dtype=torch.int64)
    # One layer at a time, since bincount needs an int64 copy.
    for layer in labels:
        counts += torch.bincount(layer.flatten().long(), minlength=num_phases)
    return counts.double() / labels.numel()


def tooth_rate(labels, axis):
    """One-voxel runs along axis per phase boundary, 0 when nothing changes:
    a jagged surface has more of them than the real structure."""
    labels = torch.as_tensor(labels).movedim(axis, 0)
    changes = labels[1:] != labels[:-1]
    boundaries = int(changes.sum())
    teeth = int((changes[1:] & changes[:-1]).sum())
    return teeth / max(boundaries, 1)
