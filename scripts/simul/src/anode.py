import numpy as np

from scripts.simul.src.packing import (
    SHAPE_LIBRARY,
    make_shape,
    nonempty,
    pack_phases,
    subvoxel_shift,
    vf_profile,
)

GRAPHITE, SILICON = 1, 2
FLAKE_WIDTH = (0.6, 1.0)  # in-plane minor/major ratio range of graphite flakes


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
    """A battery-anode-like size³ volume: 0 pore, 1 graphite, 2 silicon.

    Graphite flakes are oblate ellipsoids, graphite_aspect thick relative to
    their in-plane radius, lying in the y/x plane with normals tilted from z by
    a normal(0, graphite_tilt) angle in degrees. Silicon spheres fill the pores
    after graphite. A fraction list sets values at evenly spaced heights from
    z = 0 to z = size - 1. Radii are lognormal with sigma size_spread.
    """
    rng = np.random.default_rng() if rng is None else rng
    # Both shape libraries are drawn before packing to fix the rng order.
    graphite = graphite_shapes(
        graphite_radius, graphite_aspect, graphite_tilt, size_spread, min_section, rng
    )
    silicon = silicon_shapes(silicon_radius, size_spread, min_section, rng)
    return pack_phases(
        size,
        (
            ("graphite", GRAPHITE, graphite_vf, graphite),
            ("silicon", SILICON, silicon_vf, silicon),
        ),
        rng,
    )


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
        rotation = flake_rotation(tilt, rng)
        shapes.append(make_shape(axes, rotation, min_section, subvoxel_shift(rng)))
    return nonempty(shapes, "graphite")


def silicon_shapes(radius, spread, min_section, rng):
    shapes = [
        make_shape(
            np.full(3, radius * rng.lognormal(0.0, spread)),
            min_section=min_section,
            shift=subvoxel_shift(rng),
        )
        for _ in range(SHAPE_LIBRARY)
    ]
    return nonempty(shapes, "silicon")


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
