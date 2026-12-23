"""Colors, panels and cut-open volumes of the paper figures."""

from itertools import product

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, to_rgba_array

plt.switch_backend("Agg")

PHASE_COLORS = ("#000000", "#9E9E9E")
# Pore, graphite, silicon; the third phase light, as in the simulated slices.
ANODE_COLORS = (*PHASE_COLORS, "#F2F2F2")
# Categorical slots 1-3 of the validated default palette, in fixed order.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")
MUTED = "#6b7280"
INK = "#1f2937"
STYLE = {
    "font.size": 10,
    "axes.edgecolor": "#9ca3af",
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
}


def show(panel, labels, title, colors=PHASE_COLORS):
    """A label image without axes."""
    panel.imshow(
        np.asarray(labels),
        cmap=ListedColormap(colors),
        vmin=-0.5,
        vmax=len(colors) - 0.5,
        interpolation="nearest",
    )
    panel.set_title(title, fontsize=10, color=INK, pad=5)
    panel.set_xticks([])
    panel.set_yticks([])
    for spine in panel.spines.values():
        spine.set_visible(False)


def label_panel(panel, title, xlabel, ylabel=None, legend=False):
    panel.set_title(title, loc="left", color=INK)
    panel.set_xlabel(xlabel)
    panel.set_ylabel(ylabel or "")
    panel.grid(axis="y", color="#e5e7eb", lw=0.8)
    if legend:
        panel.legend(frameon=False, fontsize=9, labelcolor=INK)


def fill_band(panel, x, low, high, color):
    panel.fill_between(x, low, high, color=color, alpha=0.15, lw=0)


def draw_volume(panel, volume, colors):
    """The faces of a volume (x, y, z) of a 3D panel, its camera-facing octant
    removed."""
    last = tuple(size - 1 for size in volume.shape)
    center = tuple(size // 2 for size in volume.shape)
    faces = (
        # (axis, index, first, second, light); first the complete outer faces
        # away from the removed camera-facing octant,
        (0, 0, (0, last[1]), (0, last[2]), 0.88),
        (1, last[1], (0, last[0]), (0, last[2]), 0.82),
        (2, 0, (0, last[0]), (0, last[1]), 0.75),
        # then the camera-facing outer faces split around the missing 1/8 corner,
        (0, last[0], (0, last[1]), (0, center[2]), 0.88),
        (0, last[0], (center[1], last[1]), (center[2], last[2]), 0.88),
        (1, 0, (0, last[0]), (0, center[2]), 0.78),
        (1, 0, (0, center[0]), (center[2], last[2]), 0.78),
        (2, last[2], (0, center[0]), (0, last[1]), 1.08),
        (2, last[2], (center[0], last[0]), (center[1], last[1]), 1.08),
        # and the three internal faces exposed by removing x-high/y-low/z-high.
        (0, center[0], (0, center[1]), (center[2], last[2]), 0.58),
        (1, center[1], (center[0], last[0]), (center[2], last[2]), 0.66),
        (2, center[2], (center[0], last[0]), (0, center[1]), 0.68),
    )
    rgba = to_rgba_array(colors)
    for face in faces:
        _draw_face(panel, volume, rgba, *face)
    _draw_edges(panel, last)
    panel.set_xlim(0, last[0])
    panel.set_ylim(0, last[1])
    panel.set_zlim(0, last[2])
    panel.set_box_aspect(np.asarray(last, dtype=float))
    panel.view_init(elev=23, azim=-48)
    panel.set_proj_type("persp", focal_length=1.8)
    panel.set_axis_off()


def save(figure, path, pad=0.05):
    figure.savefig(
        path,
        dpi=200,
        bbox_inches="tight",
        pad_inches=pad,
        facecolor=figure.get_facecolor(),
    )
    plt.close(figure)
    print(f"Figure: {path}")


def _draw_face(panel, volume, rgba, axis, index, first, second, light):
    """The slice at index along axis over the ranges first and second of the
    other two axes; light below 1 darkens it, above 1 lightens it."""
    grids = np.meshgrid(
        *(np.arange(start, stop + 1, dtype=float) for start, stop in (first, second)),
        indexing="ij",
    )
    coordinates = [*grids]
    coordinates.insert(axis, np.full_like(grids[0], index))
    colors = rgba[np.take(volume, index, axis)[slice(*first), slice(*second)]]
    if light < 1:
        colors[..., :3] *= light
    else:
        colors[..., :3] = 1 - (1 - colors[..., :3]) / light
    panel.plot_surface(
        *coordinates,
        facecolors=colors,
        rstride=1,
        cstride=1,
        shade=False,
        linewidth=0,
        antialiased=False,
    )


def _draw_edges(panel, size):
    for axis in range(3):
        others = [other for other in range(3) if other != axis]
        for corner in product(*((0, size[other]) for other in others)):
            ends = np.zeros((2, 3))
            ends[:, others] = corner
            ends[1, axis] = size[axis]
            panel.plot(*ends.T, color="#64748b", linewidth=0.65, alpha=0.32)
