"""Random sequential addition of particle shapes into a labeled volume.

y and x wrap periodically. z is packed with padding and cropped, so neither
face is a hard wall. Each phase packs its largest particles first, then fills
what is left with whatever fits, so particles keep about their drawn sizes.
"""

import warnings

import numpy as np
from scipy import ndimage

SHAPE_LIBRARY = 48
MAX_PASSES = 16
MIN_PASS_GAIN = 0.01  # stop once a pass adds under 1% of the target
PROBE_STRIDE = 16  # every 16th voxel of a shape screens candidate centers
PROBE_BUDGET = 2_000_000  # probe points checked per vectorized batch
COARSE_PROBE = 24  # points in the first, cheap overlap screen
SEARCH_LIMIT = 200_000  # candidate centers tried per particle before skipping it


def pack_phases(size, phases, rng):
    """A size³ volume of the phases (name, label, fraction, shapes), packed in
    order; a fraction is one number or values at evenly spaced heights."""
    padding = int(np.ceil(max(np.abs(o).max() for *_, s in phases for o, _ in s)))
    volume = np.zeros((size + 2 * padding, size, size), dtype=np.uint8)
    region = slice(padding, padding + size)
    placed = []
    for name, label, fraction, shapes in phases:
        profile = vf_profile(size, padding, fraction)
        pack_phase(volume, placed, label, profile * size**2, shapes, rng)
        reached = (volume[region] == label).mean()
        target = profile[region].mean()
        if reached < target - 0.005:
            warnings.warn(
                f"{name} jammed at volume fraction {reached:.3f} "
                f"before its {target:.3f} target.",
                stacklevel=2,
            )
    return volume[region].copy()


def vf_profile(size, padding, fraction):
    """Target fraction of every z layer, padding included (held at the ends)."""
    points = np.atleast_1d(np.asarray(fraction, dtype=float))
    height = (np.arange(-padding, size + padding) / max(size - 1, 1)).clip(0, 1)
    return np.interp(height, np.linspace(0.0, 1.0, len(points)), points)


def make_shape(axes, rotation=np.eye(3), min_section=0, shift=np.zeros(3)):
    """(voxel offsets, inscribed radius) of a rotated ellipsoid centered at shift.

    Along each axis, every voxel layer keeps only its largest 2D component, and
    layers smaller than min_section voxels are dropped, so axis-aligned slices
    of the particle never show specks from rims, tips, or digital staircases.
    """
    bound = int(np.ceil(axes.max() + np.abs(shift).max()))
    grid = np.arange(-bound, bound + 1, dtype=np.int32)
    offsets = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), -1).reshape(-1, 3)
    body = (offsets - shift) @ rotation
    mask = (np.sum((body / axes) ** 2, axis=1) <= 1.0 + 1e-12).reshape((len(grid),) * 3)
    if min_section > 0:
        # Two rounds, since trimming one axis can shrink layers of another.
        for _ in range(2):
            for axis in range(3):
                for layer in np.moveaxis(mask, axis, 0):
                    labels, count = ndimage.label(layer)
                    if count:
                        sizes = np.bincount(labels.ravel())[1:]
                        largest = np.argmax(sizes)
                        keep = sizes[largest] >= min_section
                        layer[...] = (labels == largest + 1) & keep
    # A sphere this size sits inside the digital shape whatever its rotation.
    return offsets[mask.ravel()], max(0.8 * axes.min() - 1.0, 0.0)


def subvoxel_shift(rng):
    """A random center inside its voxel. Centers on voxel middles would make
    every unrotated particle an odd number of voxels wide; a whole diameter would
    then make nearly all of them that wide, so unrotated radii are best fractional."""
    return rng.uniform(-0.5, 0.5, 3)


def nonempty(shapes, name):
    """Drop shapes min_section trimmed away; placement needs at least one voxel."""
    kept = [shape for shape in shapes if len(shape[0])]
    if not kept:
        raise ValueError(f"min_section removes every {name} particle; lower it.")
    return kept


def pack_phase(volume, placed, label, budget, shapes, rng):
    occupancy = np.zeros(volume.shape[0])
    smallest = min(radius for _, radius in shapes)
    available = np.ones(volume.shape, dtype=bool)
    for center, radius in placed:
        prune(available, center, smallest + radius)

    def place(center, offsets, radius):
        positions = locate(offsets, center, volume.shape)
        indices = tuple(positions.T)
        if volume[indices].any():
            return  # the strided probe missed an occupied voxel
        added = np.bincount(positions[:, 0], minlength=len(occupancy))
        span = added > 0
        # Over the layers it spans, a particle may overfill by at most half its
        # own volume, so the profile is met on average rather than overshot.
        if (occupancy + added - budget)[span].sum() > 0.5 * added.sum():
            return
        volume[indices] = label
        placed.append((center, radius))
        occupancy[:] += added
        prune(available, center, smallest + radius)

    min_gain = MIN_PASS_GAIN * budget.sum()
    largest_first = True
    for _ in range(MAX_PASSES):
        open_layers = occupancy < budget
        if not open_layers.any():
            break
        before = occupancy.sum()
        candidates = rng.permutation(
            np.flatnonzero(available & open_layers[:, None, None])
        )
        if not len(candidates):
            break
        if largest_first:
            # Drawing shapes at random and placing whichever fits keeps
            # mostly the smallest ones, far under the drawn sizes.
            for offsets, radius in draw_largest_first(shapes, budget - occupancy, rng):
                if not (occupancy < budget).any():
                    break
                probe = offsets[::PROBE_STRIDE]
                center = find_center(
                    volume, available, occupancy, budget, candidates, probe, rng
                )
                if center is not None:
                    place(center, offsets, radius)
        else:
            start = 0
            while start < len(candidates):
                offsets, radius = shapes[rng.integers(len(shapes))]
                probe = offsets[::PROBE_STRIDE]
                end = start + max(64, PROBE_BUDGET // len(probe))
                batch = candidates[start:end]
                start = end
                for center in filter_centers(
                    volume, available, occupancy, budget, batch, probe
                ):
                    # Previous acceptances in this batch can change both checks.
                    z = center[0]
                    if available[tuple(center)] and occupancy[z] < budget[z]:
                        place(center, offsets, radius)
        if occupancy.sum() - before < min_gain:
            if not largest_first:
                break
            largest_first = False


def draw_largest_first(shapes, remaining, rng):
    """Random shapes holding the remaining volume, largest first."""
    total = np.clip(remaining, 0, None).sum()
    drawn, volume = [], 0.0
    while volume < total:
        shape = shapes[rng.integers(len(shapes))]
        drawn.append(shape)
        volume += len(shape[0])
    return sorted(drawn, key=lambda shape: -len(shape[0]))


def find_center(volume, available, occupancy, budget, candidates, probe, rng):
    """The first free center for probe from a random point of candidates,
    checking at most SEARCH_LIMIT of them; None when none fits."""
    begin = int(rng.integers(len(candidates)))
    batch_size = max(64, PROBE_BUDGET // len(probe))
    for start in range(begin, begin + min(SEARCH_LIMIT, len(candidates)), batch_size):
        batch = np.take(candidates, np.arange(start, start + batch_size), mode="wrap")
        centers = filter_centers(volume, available, occupancy, budget, batch, probe)
        if len(centers):
            return centers[0]
    return None


def filter_centers(volume, available, occupancy, budget, batch, probe):
    """Centers of batch whose probe points are all free, in batch order."""
    centers = np.stack(np.unravel_index(batch, volume.shape), axis=1)
    z = centers[:, 0]
    viable = centers[available.flat[batch] & (occupancy[z] < budget[z])]
    stride = max(1, len(probe) // COARSE_PROBE)
    viable = viable[~probe_hits(volume, viable, probe[::stride])]
    return viable[~probe_hits(volume, viable, probe)].astype(np.int32)


def probe_hits(volume, centers, probe):
    """Which centers' probe points touch an occupied voxel (z clipped)."""
    depth_n, height, width = volume.shape
    depth = centers[:, None, 0] + probe[None, :, 0]
    inside = (depth >= 0) & (depth < depth_n)
    np.clip(depth, 0, depth_n - 1, out=depth)
    rows = (centers[:, None, 1] + probe[None, :, 1]) % height
    cols = (centers[:, None, 2] + probe[None, :, 2]) % width
    occupied = volume.ravel()[(depth * height + rows) * width + cols] != 0
    return (occupied & inside).any(1)


def locate(offsets, center, shape):
    """Voxels of a shape at center: y and x wrap, z outside the volume is dropped."""
    positions = offsets + center
    positions[:, 1:] %= np.asarray(shape[1:])
    return positions[(positions[:, 0] >= 0) & (positions[:, 0] < shape[0])]


def prune(available, center, reach):
    """Mark centers within reach of center as taken; another particle whose
    inscribed sphere would overlap this one cannot start there."""
    if reach <= 0:
        return
    bound = int(np.ceil(reach))
    offsets, indices = [], []
    for axis, size in enumerate(available.shape):
        offset = np.arange(-bound, bound + 1)
        index = center[axis] + offset
        if axis:
            index %= size
        else:
            keep = (index >= 0) & (index < size)
            offset, index = offset[keep], index[keep]
        offsets.append(offset)
        indices.append(index)
    z, y, x = np.ix_(*offsets)
    hit = np.nonzero(z**2 + y**2 + x**2 <= reach**2)
    available[tuple(index[part] for index, part in zip(indices, hit))] = False
