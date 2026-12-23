"""Statistics of 3D label volumes."""

import math

import numpy as np
import scipy.ndimage as ndi
import torch

from src.axes import AXES, SLOPE_AXES
from src.data.resize import downsample_labels

# Smaller particles have no meaningful slope.
MIN_PARTICLE_VOXELS = 8
# Slopes closer to zero than this count as untilted.
TILT_THRESHOLD = 0.05


def spanning_fractions(mask):
    """Per axis, the share of the mask in components that touch both faces."""
    phase_voxels = int(mask.sum())
    if phase_voxels == 0:
        return 0.0, 0.0, 0.0
    components, _ = ndi.label(mask)
    sizes = np.bincount(components.reshape(-1))
    fractions = []
    for axis in AXES:
        first = np.take(components, 0, axis=axis)
        last = np.take(components, -1, axis=axis)
        spanning = np.intersect1d(first, last)
        spanning = spanning[spanning != 0]
        fractions.append(float(sizes[spanning].sum() / phase_voxels))
    return tuple(fractions)


def tortuosity(volume, phase, axis, device):
    """Tortuosity of a phase along axis; inf when it does not cross the volume."""
    import taufactor as tau

    conductive = np.moveaxis(np.asarray(volume) == phase, axis, 0)
    # The solver does not converge without a path between the two faces.
    if spanning_fractions(conductive)[0] == 0.0:
        return math.inf
    conductive = conductive.astype(np.uint8)
    solver = tau.Solver(conductive, device=str(torch.device(device)))
    # An ordinary volume takes a few hundred iterations, a nearly blocked one more
    # than the solver's default limit of 10,000.
    solver.solve(iter_limit=50_000, verbose=False, conv_crit=1e-3)
    if not solver.converged:
        raise RuntimeError("tortuosity solver did not converge.")
    result = float(np.asarray(solver.tau).reshape(-1)[0])
    if math.isnan(result) or result <= 0:
        raise RuntimeError("tortuosity solver returned an invalid result.")
    return result


def component_slopes(labels, phase):
    """The slope of every connected particle of a phase: {name of SLOPE_AXES:
    one value per particle}, from the covariance of its voxel positions."""
    labels = np.asarray(labels)
    components, count = ndi.label(labels == phase)
    y, x = (axis.ravel().astype(np.float64) for axis in np.indices(labels.shape[1:]))
    # Moments add up one z slice at a time, so memory follows the slice area.
    names = ("n", "z", "y", "x", "zy", "zx", "yx", "yy", "xx")
    sums = {name: np.zeros(count + 1) for name in names}
    for z, plane in enumerate(components):
        flat = plane.ravel()
        inside = flat > 0
        flat, ys, xs = flat[inside], y[inside], x[inside]

        def total(weights=None):
            return np.bincount(flat, weights, minlength=count + 1)

        n, sy, sx = total(), total(ys), total(xs)
        for name, value in (
            ("n", n),
            ("z", z * n),
            ("y", sy),
            ("x", sx),
            ("zy", z * sy),
            ("zx", z * sx),
            ("yx", total(ys * xs)),
            ("yy", total(ys * ys)),
            ("xx", total(xs * xs)),
        ):
            sums[name] += value
    size = sums["n"][1:]
    keep = size >= MIN_PARTICLE_VOXELS
    means = {name: sums[name][1:][keep] / size[keep] for name in names[1:]}
    slopes = {}
    for name in SLOPE_AXES:
        first, second = name
        cov = means[name] - means[first] * means[second]
        var = means[second * 2] - means[second] ** 2
        valid = var > 1e-9
        slopes[name] = cov[valid] / var[valid]
    return slopes


def tilt_balance(volumes, phase):
    """Signed tilt statistics of one phase, pooled over volumes; balance and mean
    stay near zero for a mirror-symmetric structure."""
    slopes = [component_slopes(volume, phase) for volume in volumes]
    result = {}
    for name in SLOPE_AXES:
        values = np.concatenate([particles[name] for particles in slopes])
        count = len(values)
        positive = float((values > TILT_THRESHOLD).mean()) if count else 0.0
        negative = float((values < -TILT_THRESHOLD).mean()) if count else 0.0
        result[name] = {
            "count": count,
            "positive": positive,
            "negative": negative,
            "balance": positive - negative,
            "mean": float(values.mean()) if count else 0.0,
            "sem": float(values.std(ddof=1) / np.sqrt(count)) if count > 1 else 0.0,
        }
    return result


def lr_mse(high, low):
    """MSE between HR labels averaged over LR voxels and the LR fractions
    [K, D, H, W] they refine."""
    coarse = downsample_labels(high, len(low), low.shape[1:])
    return float((coarse - low).square().mean())
