import torch

from src.axes import PLANE_DIRECTIONS, PLANES
from src.stats.pairs import section_pairs

# Rows of generated sections matched at once; bounds the matching memory.
MATCH_CHUNK = 128


def real_transition_loss(real, fake, max_gap, real_depths, fake_depths):
    """Match the phase-pair tables of real and generated sections at equal
    in-plane separations, per direction and gap.

    real, fake: {axis: [B, K, rows, columns]} sections. Side planes (their
    rows are z) carry depths {axis: [B, rows]} and are compared row by row
    against the real rows at overlapping depths; xy sections over all rows.
    """
    zero = next(iter(fake.values())).sum(dtype=torch.float32) * 0.0
    groups = {}
    with torch.autocast(device_type=zero.device.type, enabled=False):
        for axis, generated in fake.items():
            observed = real[axis].detach()
            for dim, direction in enumerate(PLANE_DIRECTIONS[PLANES[axis]], 2):
                limit = min(max_gap + 1, observed.shape[dim], generated.shape[dim])
                for gap in range(1, limit):
                    with torch.no_grad():
                        target = section_pairs(observed, dim, gap)
                    predicted = section_pairs(generated, dim, gap)
                    if axis in fake_depths:
                        error, count = match_depth(
                            target,
                            predicted,
                            real_depths[axis],
                            fake_depths[axis],
                            dim,
                            gap,
                        )
                    else:
                        difference = target.mean((0, 1)) - predicted.mean((0, 1))
                        error = 0.5 * difference.abs().sum()
                        count = error.new_ones(())
                    groups.setdefault((direction, gap), []).append((error, count))
        losses, diagnostics = [], {}
        for (direction, gap), values in groups.items():
            errors = torch.stack([error for error, _ in values])
            counts = torch.stack([count for _, count in values])
            valid = counts > 0
            loss = (errors * valid).sum() / valid.sum().clamp_min(1)
            losses.append(loss)
            key = f"real_transition/{direction}/gap{gap}"
            diagnostics[key] = loss.detach()
        if not losses:
            return zero, diagnostics
        return torch.stack(losses).mean(), diagnostics


def match_depth(real, fake, real_depth, fake_depth, dim, gap):
    """Mean half-L1 distance of each generated row's table from the real
    tables, weighted by how much their depth intervals overlap."""
    real = real.flatten(0, 1)
    fake = fake.flatten(0, 1)
    real_low, real_high = depth_intervals(real_depth, dim, gap)
    fake_low, fake_high = depth_intervals(fake_depth, dim, gap)
    errors, counts = [], []
    for start in range(0, len(fake), MATCH_CHUNK):
        stop = start + MATCH_CHUNK
        overlap = (
            torch.minimum(fake_high[start:stop, None], real_high[None])
            - torch.maximum(fake_low[start:stop, None], real_low[None])
        ).clamp_min(0)
        weight = overlap.sum(1)
        target = torch.einsum("fr,rcd->fcd", overlap, real)
        target = target / weight.clamp_min(1e-8)[:, None, None]
        valid = weight > 1e-8
        error = 0.5 * (fake[start:stop] - target).abs().sum((1, 2))
        errors.append((error * valid).sum())
        counts.append(valid.sum())
    count = torch.stack(counts).sum()
    return torch.stack(errors).sum() / count.clamp_min(1), count


def depth_intervals(depth, dim, gap):
    """The depth span of each pair-table row: [B * rows] lows and highs.
    Pairs along z (dim 2) sit between their two rows."""
    rows = depth.float()
    width = (rows[:, 1:] - rows[:, :-1]).mean(1, keepdim=True)
    centers = (rows[:, :-gap] + rows[:, gap:]) * 0.5 if dim == 2 else rows
    return (centers - width * 0.5).flatten(), (centers + width * 0.5).flatten()
