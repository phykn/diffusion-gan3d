import numpy as np

from scripts.simul.src.packing import (
    SHAPE_LIBRARY,
    make_shape,
    pack_phases,
    subvoxel_shift,
)

BIG, SMALL = 2, 1


def pack_particles(
    size, big_radius, big_elongation, big_vf, small_radius, small_vf, rng=None
):
    """A size³ volume of big particles stretched along z (2) and small spheres (1).

    A big particle keeps the volume of a big_radius sphere, big_elongation
    times longer in z than across.
    """
    rng = np.random.default_rng() if rng is None else rng
    short = big_radius / big_elongation ** (1 / 3)
    big = shape_library(np.array((short * big_elongation, short, short)), rng)
    small = shape_library(np.full(3, float(small_radius)), rng)
    return pack_phases(
        size,
        (("big", BIG, big_vf, big), ("small", SMALL, small_vf, small)),
        rng,
    )


def shape_library(axes, rng):
    return [make_shape(axes, shift=subvoxel_shift(rng)) for _ in range(SHAPE_LIBRARY)]


def check_particles(size, big_radius, big_elongation, big_vf, small_radius, small_vf):
    if type(size) is not int or size < 1:
        raise ValueError("size must be a positive integer.")
    if big_radius < 1 or small_radius < 1:
        raise ValueError("radii must be at least one voxel.")
    if not np.isfinite(big_elongation) or big_elongation <= 0.0:
        raise ValueError("big_elongation must be positive.")
    if not 0.0 <= big_vf <= 1.0 or not 0.0 <= small_vf <= 1.0:
        raise ValueError("volume fractions must be between zero and one.")
    if big_vf + small_vf > 1.0:
        raise ValueError("big_vf and small_vf must sum to at most one.")
