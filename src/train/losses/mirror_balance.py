import torch
from scipy.fft import next_fast_len

from src.axes import SLOPE_AXES
from src.config.schema import MIRROR_MAX_GAP, MIRROR_TOLERANCE

# Offset directions (along first, along mirrored axis) as multiples of the gap.
SLOPES = ((1, 1), (1, 2), (2, 1))


def mirror_balance_loss(probs):
    """Penalize per-volume differences between mirrored diagonal statistics.

    A mirror-symmetric structure has the same phase pairs along (+a, +b) as along
    (+a, -b). Axis-aligned statistics cannot see a shear such as f(y, x - z): it
    keeps xy and yz sections realistic and turns only xz sections into stripes.
    Each plane mirrors its second axis, so z is never reversed.
    """
    losses, diagnostics = [], {}
    with torch.autocast(device_type=probs.device.type, enabled=False):
        probs = probs.float()
        shape = probs.shape[2:]
        # One FFT gives every offset's pair sums, ~15x faster on MPS than shifts.
        correlations = pair_correlations(probs, 2 * MIRROR_MAX_GAP)
        for name, (first, second) in SLOPE_AXES.items():
            offsets = [
                (gap * slope_a, gap * slope_b)
                for gap in range(1, MIRROR_MAX_GAP + 1)
                for slope_a, slope_b in SLOPES
                if gap * slope_a < shape[first] and gap * slope_b < shape[second]
            ]
            errors = mirror_differences(correlations, shape, first, second, offsets)
            losses.append((errors - MIRROR_TOLERANCE).relu().mean())
            diagnostics[f"mirror_balance/{name}/difference"] = errors.mean().detach()
            diagnostics[f"mirror_balance/{name}/max"] = errors.amax(-1).mean().detach()
        return torch.stack(losses).mean(), diagnostics


def pair_correlations(probs, reach):
    """Sums of probs[:, p](x) * probs[:, q](x + o) over x, indexed [b, p, q, *o];
    a negative offset sits at its index modulo the padded size."""
    depth, height, width = probs.shape[2:]
    # Sizes with large prime factors, such as 136 = 8 * 17, take MPS several times
    # longer than slightly larger ones without.
    sizes = [
        next_fast_len(n + min(reach, n - 1), real=True) for n in (depth, height, width)
    ]
    # Padding by hand: MPS pads five-dimensional tensors on a fallback that warns.
    padded = probs.new_zeros(*probs.shape[:2], *sizes)
    padded[..., :depth, :height, :width] = probs
    spectrum = torch.fft.rfftn(padded, dim=(-3, -2, -1))
    cross = spectrum.conj()[:, :, None] * spectrum[:, None]
    return torch.fft.irfftn(cross, s=sizes, dim=(-3, -2, -1))


def mirror_differences(correlations, shape, first, second, offsets):
    """Per volume and offset (a, b), half the L1 distance between the pair tables
    at (+a, +b) and (+a, -b) in the plane of volume axes first and second."""
    a, b = (torch.tensor(side, device=correlations.device) for side in zip(*offsets))
    sizes = correlations.shape[-3:]

    def at(along_first, along_second):
        index = [torch.zeros_like(a)] * 3
        index[first] = along_first % sizes[first]
        index[second] = along_second % sizes[second]
        return correlations[..., index[0], index[1], index[2]]

    # (q, p) at o is (p, q) at -o, so each sum adds both to count pairs undirected.
    plus = at(a, b) + at(-a, -b)
    minus = at(a, -b) + at(-a, b)
    voxels = (shape[first] - a) * (shape[second] - b) * shape[3 - first - second]
    return (plus - minus).abs().sum((1, 2)) * 0.25 / voxels
