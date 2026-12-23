import torch

from src.axes import PLANE_DIRECTIONS, PLANES
from src.config.schema import TRANSITION_MAX_GAP

# Rows of generated sections matched at once; bounds the matching memory.
MATCH_CHUNK = 128


def real_transition_loss(planes):
    """Match the phase-pair tables of real and generated sections at equal
    in-plane separations, per direction and gap.

    planes: {axis: (real, generated)} Sections of the side planes, whose rows
    are z. Each generated row is compared with the real rows at overlapping
    depths.
    """
    # z is a direction of both side planes, y and x of one each.
    matches = {}
    with torch.autocast(device_type=_device_type(planes), enabled=False):
        for axis, (real, fake) in planes.items():
            for dim, direction in enumerate(PLANE_DIRECTIONS[PLANES[axis]], 2):
                size = fake.images.shape[dim]
                for gap in range(1, min(TRANSITION_MAX_GAP + 1, size)):
                    match = match_depth(
                        pair_tables(real.images, dim, gap),
                        pair_tables(fake.images, dim, gap),
                        real.depths,
                        fake.depths,
                        dim,
                        gap,
                    )
                    matches.setdefault((direction, gap), []).append(match)
        losses, diagnostics = [], {}
        for (direction, gap), values in matches.items():
            errors, counts = map(torch.stack, zip(*values))
            valid = counts > 0
            loss = (errors * valid).sum() / valid.sum().clamp_min(1)
            losses.append(loss)
            diagnostics[f"real_transition/{direction}/gap{gap}"] = loss.detach()
        return torch.stack(losses).mean(), diagnostics


def pair_tables(images, dim, gap):
    """How often phase i sits `gap` before phase j along dim (2 or 3), per row
    of [B, K, H, W] sections: [B, rows, K, K]."""
    length = images.shape[dim] - gap
    left = images.narrow(dim, 0, length).float()
    right = images.narrow(dim, gap, length).float()
    return torch.einsum("bcrw,bdrw->brcd", left, right) / left.shape[-1]


def match_depth(real, fake, real_depth, fake_depth, dim, gap):
    """Mean half-L1 distance of each generated row's table from the real
    tables, weighted by how much their depth intervals overlap; and the number
    of generated rows that overlap any."""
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
    width = (depth[:, 1:] - depth[:, :-1]).mean(1, keepdim=True)
    centers = (depth[:, :-gap] + depth[:, gap:]) * 0.5 if dim == 2 else depth
    return (centers - width * 0.5).flatten(), (centers + width * 0.5).flatten()


def _device_type(planes):
    real, _ = next(iter(planes.values()))
    return real.images.device.type
