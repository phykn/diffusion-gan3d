import torch
import torch.nn.functional as F

from src.axes import PLANE_DIRECTIONS, PLANES
from src.config.schema import TRANSITION_MAX_GAP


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
                matches.setdefault(direction, []).append(match_depth(real, fake, dim))
        losses, diagnostics = [], {}
        for direction, values in matches.items():
            errors, counts = map(torch.stack, zip(*values))
            valid = counts > 0
            loss = (errors * valid).sum(0) / valid.sum(0).clamp_min(1)
            losses.append(loss)
            for gap, value in enumerate(loss.detach().unbind(), 1):
                diagnostics[f"real_transition/{direction}/gap{gap}"] = value
        return torch.cat(losses).mean(), diagnostics


def match_depth(real, fake, dim):
    """Mean half-L1 distance of each generated row's table from the real
    tables, weighted by how much their depth intervals overlap; and the number
    of generated rows that overlap any. Both per gap."""
    # All gaps at once: MPS spends most of its time on starting many small steps.
    gaps = range(1, min(TRANSITION_MAX_GAP + 1, fake.images.shape[dim]))
    real_low, real_high = depth_intervals(real.depths, dim, gaps)
    fake_low, fake_high = depth_intervals(fake.depths, dim, gaps)
    overlap = (
        torch.minimum(fake_high[:, :, None], real_high[:, None])
        - torch.maximum(fake_low[:, :, None], real_low[:, None])
    ).clamp_min(0)
    weight = overlap.sum(2)
    target = overlap @ pair_tables(real.images, dim, gaps)
    target = target / weight.clamp_min(1e-8)[:, :, None]
    valid = weight > 1e-8
    errors = 0.5 * (pair_tables(fake.images, dim, gaps) - target).abs().sum(2)
    count = valid.sum(1).expand(len(gaps))
    return (errors * valid).sum(1) / count.clamp_min(1), count


def pair_tables(images, dim, gaps):
    """How often phase i sits a gap before phase j along dim (2 or 3), per row
    of [B, K, H, W] sections: [gaps, B * H, K * K]."""
    images = images.float()
    later = _shift(images, dim, gaps)
    pairs = images.transpose(1, 2) @ later.permute(0, 1, 3, 4, 2)
    length = images.shape[3]
    if dim == 3:
        length = length - _column(gaps, images)[..., None]
    return pairs.flatten(1, 2).flatten(2) / length


def depth_intervals(depths, dim, gaps):
    """The depth span of each pair-table row: [gaps or 1, B * H] lows and highs."""
    half = (depths[:, 1:] - depths[:, :-1]).mean(1, keepdim=True) * 0.5
    if dim == 3:
        return (depths - half).view(1, -1), (depths + half).view(1, -1)
    # Pairs along z sit between their two rows; the last rows have no partner and
    # get an empty span.
    centers = (depths + _shift(depths, 1, gaps)) * 0.5
    rows = torch.arange(depths.shape[1], device=depths.device)
    paired = (rows + _column(gaps, depths) < depths.shape[1])[:, None]
    low = torch.where(paired, centers - half, torch.inf)
    high = torch.where(paired, centers + half, -torch.inf)
    return low.flatten(1), high.flatten(1)


def _shift(values, dim, gaps):
    """values moved towards the start of dim by each gap, zeros behind them."""
    size = values.shape[dim]
    padding = (0, 0) * (values.ndim - 1 - dim) + (0, len(gaps))
    padded = F.pad(values, padding)
    return torch.stack([padded.narrow(dim, gap, size) for gap in gaps])


def _column(gaps, like):
    return torch.arange(1, len(gaps) + 1, device=like.device)[:, None]


def _device_type(planes):
    real, _ = next(iter(planes.values()))
    return real.images.device.type
