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


class PhasePacker:
    """Adds one phase to a volume. budget is its voxels per z layer, shapes the
    (offsets, inscribed radius) to draw from, and placed the (center, radius)
    of every particle so far, which it extends."""

    def __init__(self, volume, placed, label, budget, shapes, rng):
        self.volume = volume
        self.placed = placed
        self.label = label
        self.budget = budget
        self.shapes = shapes
        self.rng = rng
        self.occupancy = np.zeros(volume.shape[0])
        # Centers where even the smallest shape would overlap a particle are out.
        self.smallest = min(radius for _, radius in shapes)
        self.available = np.ones(volume.shape, dtype=bool)
        for center, radius in placed:
            self._prune(center, radius)

    def pack(self):
        min_gain = MIN_PASS_GAIN * self.budget.sum()
        largest_first = True
        for _ in range(MAX_PASSES):
            open_layers = self.occupancy < self.budget
            if not open_layers.any():
                break
            before = self.occupancy.sum()
            candidates = self.rng.permutation(
                np.flatnonzero(self.available & open_layers[:, None, None])
            )
            if not len(candidates):
                break
            if largest_first:
                self._pack_largest_first(candidates)
            else:
                self._fill_gaps(candidates)
            if self.occupancy.sum() - before < min_gain:
                if not largest_first:
                    break
                largest_first = False

    def _pack_largest_first(self, candidates):
        """Place random shapes that hold the remaining volume, largest first:
        placing whichever fits instead keeps mostly the smallest ones, far under
        the drawn sizes."""
        remaining = np.clip(self.budget - self.occupancy, 0, None).sum()
        drawn, volume = [], 0.0
        while volume < remaining:
            drawn.append(self._draw_shape())
            volume += len(drawn[-1][0])
        for offsets, radius in sorted(drawn, key=lambda shape: -len(shape[0])):
            if not (self.occupancy < self.budget).any():
                break
            center = self._find_center(candidates, offsets[::PROBE_STRIDE])
            if center is not None:
                self._place(center, offsets, radius)

    def _fill_gaps(self, candidates):
        """Try every candidate once, a batch of them per random shape."""
        start = 0
        while start < len(candidates):
            offsets, radius = self._draw_shape()
            probe = offsets[::PROBE_STRIDE]
            batch = candidates[start : start + batch_size(probe)]
            start += len(batch)
            for center in self._free_centers(batch, probe):
                # Previous acceptances in this batch can change both checks.
                z = center[0]
                if self.available[tuple(center)] and self.occupancy[z] < self.budget[z]:
                    self._place(center, offsets, radius)

    def _draw_shape(self):
        return self.shapes[self.rng.integers(len(self.shapes))]

    def _find_center(self, candidates, probe):
        """The first free center for probe from a random point of candidates,
        checking at most SEARCH_LIMIT of them; None when none fits."""
        begin = int(self.rng.integers(len(candidates)))
        size = batch_size(probe)
        for start in range(begin, begin + min(SEARCH_LIMIT, len(candidates)), size):
            batch = np.take(candidates, np.arange(start, start + size), mode="wrap")
            centers = self._free_centers(batch, probe)
            if len(centers):
                return centers[0]
        return None

    def _free_centers(self, batch, probe):
        """Centers of batch whose probe points are all free, in batch order."""
        centers = np.stack(np.unravel_index(batch, self.volume.shape), axis=1)
        z = centers[:, 0]
        is_open = self.available.flat[batch] & (self.occupancy[z] < self.budget[z])
        centers = centers[is_open]
        stride = max(1, len(probe) // COARSE_PROBE)
        centers = centers[~self._hits(centers, probe[::stride])]
        return centers[~self._hits(centers, probe)].astype(np.int32)

    def _hits(self, centers, probe):
        """Which centers' probe points touch an occupied voxel."""
        layers, height, width = self.volume.shape
        z = centers[:, None, 0] + probe[None, :, 0]
        inside = (z >= 0) & (z < layers)
        np.clip(z, 0, layers - 1, out=z)
        y = (centers[:, None, 1] + probe[None, :, 1]) % height
        x = (centers[:, None, 2] + probe[None, :, 2]) % width
        occupied = self.volume.ravel()[(z * height + y) * width + x] != 0
        return (occupied & inside).any(1)

    def _place(self, center, offsets, radius):
        """Add a particle, unless it overlaps one or overfills its layers."""
        layers, height, width = self.volume.shape
        z, y, x = (offsets + center).T
        inside = (z >= 0) & (z < layers)
        voxels = z[inside], y[inside] % height, x[inside] % width
        if self.volume[voxels].any():
            return  # the strided probe missed an occupied voxel
        added = np.bincount(voxels[0], minlength=layers)
        span = added > 0
        # Over the layers it spans, a particle may overfill by at most half its
        # own volume, so the profile is met on average rather than overshot.
        if (self.occupancy + added - self.budget)[span].sum() > 0.5 * added.sum():
            return
        self.volume[voxels] = self.label
        self.placed.append((center, radius))
        self.occupancy += added
        self._prune(center, radius)

    def _prune(self, center, radius):
        """Mark the centers too close to a particle for the smallest shape:
        their inscribed spheres would overlap."""
        reach = self.smallest + radius
        if reach <= 0:
            return
        bound = int(np.ceil(reach))
        offset = np.arange(-bound, bound + 1)
        layers, height, width = self.available.shape
        rows = center[0] + offset
        inside = (rows >= 0) & (rows < layers)
        z, y, x = np.ix_(offset[inside], offset, offset)
        hit = np.nonzero(z**2 + y**2 + x**2 <= reach**2)
        axes = rows[inside], (center[1] + offset) % height, (center[2] + offset) % width
        self.available[tuple(axis[part] for axis, part in zip(axes, hit))] = False


def pack_phases(size, phases, rng):
    """A size³ volume of the phases (name, label, fraction, shapes), packed in
    order; a fraction is one number or values at evenly spaced heights."""
    padding = int(np.ceil(max(np.abs(o).max() for *_, s in phases for o, _ in s)))
    volume = np.zeros((size + 2 * padding, size, size), dtype=np.uint8)
    region = slice(padding, padding + size)
    placed = []
    for name, label, fraction, shapes in phases:
        profile = vf_profile(size, padding, fraction)
        PhasePacker(volume, placed, label, profile * size**2, shapes, rng).pack()
        reached = (volume[region] == label).mean()
        target = profile[region].mean()
        if reached < target - 0.005:
            warnings.warn(
                f"{name} jammed at volume fraction {reached:.3f} "
                f"before its {target:.3f} target.",
                stacklevel=2,
            )
    return volume[region].copy()


def batch_size(probe):
    """Candidate centers to check at once for a probe."""
    return max(64, PROBE_BUDGET // len(probe))


def vf_profile(size, padding, fraction):
    """Target fraction of every z layer, padding included (held at the ends)."""
    points = np.atleast_1d(np.asarray(fraction, dtype=float))
    height = (np.arange(-padding, size + padding) / max(size - 1, 1)).clip(0, 1)
    return np.interp(height, np.linspace(0.0, 1.0, len(points)), points)


def make_shape(axes, shift, rotation=None, min_section=0):
    """(voxel offsets, inscribed radius) of an ellipsoid centered at shift.

    Along each axis, every voxel layer keeps only its largest 2D component, and
    layers smaller than min_section voxels are dropped, so axis-aligned slices
    of the particle never show specks from rims, tips, or digital staircases.
    """
    bound = int(np.ceil(axes.max() + np.abs(shift).max()))
    grid = np.arange(-bound, bound + 1, dtype=np.int32)
    offsets = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), -1).reshape(-1, 3)
    body = offsets - shift
    if rotation is not None:
        body = body @ rotation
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


def check_sizes(size, *radii):
    if type(size) is not int or size < 1:
        raise ValueError("size must be a positive integer.")
    if any(radius < 1 for radius in radii):
        raise ValueError("radii must be at least one voxel.")


def nonempty(shapes, name):
    """Drop shapes min_section trimmed away; placement needs at least one voxel."""
    kept = [shape for shape in shapes if len(shape[0])]
    if not kept:
        raise ValueError(f"min_section removes every {name} particle; lower it.")
    return kept
