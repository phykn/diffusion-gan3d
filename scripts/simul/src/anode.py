import warnings

import numpy as np
from scipy import ndimage

from scripts.simul.src.geometry import (
    PROBE_STRIDE,
    invalidate_centers,
    locate,
    radius_profile,
)

PORE, GRAPHITE, SILICON = 0, 1, 2
SHAPE_LIBRARY = 48
FLAKE_WIDTH = (0.6, 1.0)  # in-plane minor/major ratio range of graphite flakes
MAX_PASSES = 16
MIN_PASS_GAIN = 0.01  # stop once a pass adds under 1% of the target
PROBE_BUDGET = 2_000_000  # probe points checked per vectorized batch
COARSE_PROBE = 24  # points in the first, cheap overlap screen
SEARCH_LIMIT = 200_000  # candidate centers tried per particle before skipping it


def pack_anode(
    size,
    graphite_radius,
    graphite_aspect,
    graphite_tilt,
    graphite_vf,
    silicon_radius,
    silicon_vf,
    size_spread=0.0,
    min_section=0,
    rng=None,
):
    """Pack a battery-anode-like size³ volume: 0 pore, 1 graphite, 2 silicon.

    Graphite flakes are oblate ellipsoids, graphite_aspect thick relative to
    their in-plane radius, lying in the y/x plane with normals tilted from z by
    a normal(0, graphite_tilt) angle in degrees. Silicon spheres fill the pores
    after graphite. A volume fraction is either one number or a list of values
    at evenly spaced heights from z=0 to z=size-1, linearly interpolated along
    z, the electrode thickness; a particle is accepted only while its center
    slice is below that slice's target.
    Radii are lognormal with sigma size_spread. Each phase packs largest first,
    then fills what is left with whatever fits, so the particles keep about
    their drawn sizes instead of mostly the smallest. y/x wrap; z is packed with
    padding and cropped so neither face is a hard wall.
    """
    rng = np.random.default_rng() if rng is None else rng
    spread = np.exp(3 * size_spread)
    padding = int(np.ceil(graphite_radius * spread))
    volume = np.zeros((size + 2 * padding, size, size), dtype=np.uint8)
    region = (slice(padding, padding + size), slice(None), slice(None))
    periodic = np.array((False, True, True))
    inscribed: list[tuple[np.ndarray, float]] = []
    # Both shape libraries are drawn before packing to fix the rng order.
    phases = (
        (
            "graphite",
            GRAPHITE,
            graphite_vf,
            graphite_shapes(
                graphite_radius,
                graphite_aspect,
                graphite_tilt,
                size_spread,
                min_section,
                rng,
            ),
        ),
        (
            "silicon",
            SILICON,
            silicon_vf,
            silicon_shapes(silicon_radius, size_spread, min_section, rng),
        ),
    )
    for name, label, vf, shapes in phases:
        profile = vf_profile(size, padding, vf)
        pack_phase(volume, inscribed, label, profile * size**2, shapes, periodic, rng)
        reached = (volume[region] == label).mean()
        target = profile[padding : padding + size].mean()
        if reached < target - 0.005:
            warnings.warn(
                f"{name} jammed at volume fraction {reached:.3f} "
                f"before its {target:.3f} target.",
                stacklevel=2,
            )
    return volume[region].copy()


def vf_profile(size, padding, vf):
    points = np.atleast_1d(np.asarray(vf, dtype=float))
    height = radius_profile(size, padding, (0.0, 1.0))
    return np.interp(height, np.linspace(0.0, 1.0, len(points)), points)


def depth_profile(geometry):
    """Target [pore, graphite, silicon] fractions over z, as a generation
    profile target (depth 0 at z = 0, 1 at the last z)."""
    graphite = np.atleast_1d(np.asarray(geometry["graphite_vf"], dtype=float))
    silicon = np.atleast_1d(np.asarray(geometry["silicon_vf"], dtype=float))
    graphite_knots = np.linspace(0, 1, len(graphite))
    silicon_knots = np.linspace(0, 1, len(silicon))
    depths = np.unique(np.concatenate(([0.0, 1.0], graphite_knots, silicon_knots)))
    graphite_fractions = np.interp(depths, graphite_knots, graphite)
    silicon_fractions = np.interp(depths, silicon_knots, silicon)
    points = []
    for depth, g, s in zip(depths, graphite_fractions, silicon_fractions, strict=True):
        g, s = round(float(g), 6), round(float(s), 6)
        points.append([round(float(depth), 6), [round(1.0 - g - s, 6), g, s]])
    return {"interpolation": "linear", "points": points}


def check_anode(
    size,
    graphite_radius,
    graphite_aspect,
    graphite_tilt,
    graphite_vf,
    silicon_radius,
    silicon_vf,
    size_spread,
    min_section,
):
    if type(size) is not int or size < 1:
        raise ValueError("size must be a positive integer.")
    if graphite_radius < 1 or silicon_radius < 1:
        raise ValueError("radii must be at least one voxel.")
    if not 0.0 < graphite_aspect <= 1.0:
        raise ValueError("graphite_aspect must be in (0, 1].")
    if not np.isfinite(graphite_tilt) or graphite_tilt < 0:
        raise ValueError("graphite_tilt must be a non-negative angle in degrees.")
    for name, vf in (("graphite_vf", graphite_vf), ("silicon_vf", silicon_vf)):
        value = np.asarray(vf, dtype=float)
        if value.ndim > 1 or value.size == 0 or not ((value >= 0) & (value <= 1)).all():
            raise ValueError(
                f"{name} must be a fraction or a list of fractions in [0, 1]."
            )
    profiles = [vf_profile(size, 0, vf) for vf in (graphite_vf, silicon_vf)]
    if (profiles[0] + profiles[1] > 1.0 + 1e-9).any():
        raise ValueError("graphite_vf and silicon_vf must sum to at most one.")
    if not 0.0 <= size_spread <= 1.0:
        raise ValueError("size_spread must be in [0, 1].")
    if type(min_section) is not int or min_section < 0:
        raise ValueError("min_section must be a non-negative integer.")


def graphite_shapes(radius, aspect, tilt, spread, min_section, rng):
    shapes = []
    for _ in range(SHAPE_LIBRARY):
        major = radius * rng.lognormal(0.0, spread)
        axes = np.array((major * aspect, major, major * rng.uniform(*FLAKE_WIDTH)))
        shapes.append(make_shape(axes, flake_rotation(tilt, rng), min_section))
    return nonempty(shapes, "graphite")


def silicon_shapes(radius, spread, min_section, rng):
    shapes = [
        make_shape(
            np.full(3, radius * rng.lognormal(0.0, spread)), np.eye(3), min_section
        )
        for _ in range(SHAPE_LIBRARY)
    ]
    return nonempty(shapes, "silicon")


def nonempty(shapes, name):
    """Drop shapes min_section trimmed away; placement needs at least one voxel."""
    kept = [shape for shape in shapes if len(shape[0])]
    if not kept:
        raise ValueError(f"min_section removes every {name} particle; lower it.")
    return kept


def flake_rotation(tilt, rng):
    """Rotate body (z, y, x) so the flake normal leaves z by a random tilt."""
    angle = np.deg2rad(rng.normal(0.0, tilt))
    azimuth, spin = rng.uniform(0.0, 2 * np.pi, 2)
    return about_z(azimuth) @ tilt_toward_x(angle) @ about_z(spin)


def about_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array(((1, 0, 0), (0, c, -s), (0, s, c)))


def tilt_toward_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array(((c, 0, -s), (0, 1, 0), (s, 0, c)))


def make_shape(axes, rotation, min_section):
    """Return (voxel offsets, inscribed radius) of a rotated ellipsoid.

    Along each axis, every voxel layer keeps only its largest 2D component, and
    layers smaller than min_section voxels are dropped, so axis-aligned slices
    of the particle never show specks from rims, tips, or digital staircases.
    """
    bound = int(np.ceil(axes.max()))
    grid = np.arange(-bound, bound + 1, dtype=np.int32)
    offsets = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), -1).reshape(-1, 3)
    body = offsets @ rotation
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


def pack_phase(volume, placed, label, budget, shapes, periodic, rng):
    extent = np.asarray(volume.shape)
    occupancy = np.zeros(volume.shape[0])
    smallest = min(radius for _, radius in shapes)
    available = np.ones(volume.shape, dtype=bool)
    for center, radius in placed:
        prune(available, center, smallest + radius, periodic)

    def place(center, offsets, radius):
        positions = locate(offsets, center, extent, periodic)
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
        prune(available, center, smallest + radius, periodic)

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
            # Fill what the largest-first passes left with whatever fits.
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
    """Return which centers' probe points touch an occupied voxel (z clipped)."""
    depth_n, height, width = volume.shape
    depth = centers[:, None, 0] + probe[None, :, 0]
    inside = (depth >= 0) & (depth < depth_n)
    np.clip(depth, 0, depth_n - 1, out=depth)
    rows = (centers[:, None, 1] + probe[None, :, 1]) % height
    cols = (centers[:, None, 2] + probe[None, :, 2]) % width
    occupied = volume.ravel()[(depth * height + rows) * width + cols] != 0
    return (occupied & inside).any(1)


def prune(valid, center, reach, periodic):
    if reach > 0:
        invalidate_centers(valid, center, np.zeros(3), np.full(3, reach), periodic)
