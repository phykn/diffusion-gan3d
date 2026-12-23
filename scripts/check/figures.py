"""Figures of label images and volumes, and the Napari viewer."""

import matplotlib.pyplot as plt

from src.axes import PLANES

# The scripts only save their figures.
plt.switch_backend("Agg")


def show_labels(panel, image, num_phases, title, cmap="gray"):
    panel.imshow(
        image.numpy(),
        cmap=cmap,
        vmin=-0.5,
        vmax=num_phases - 0.5,
        interpolation="nearest",
    )
    panel.set_title(title)
    panel.axis("off")


def black_to_white(num_phases):
    """A colormap for show_labels with the first phase black and the last white."""
    return plt.get_cmap("gray", num_phases)


def save_preview(volume, num_phases, path):
    """The middle xy, xz and yz sections of a volume."""
    fig, panels = plt.subplots(1, 3, figsize=(10, 4))
    for axis, (panel, plane) in enumerate(zip(panels, PLANES, strict=True)):
        image = volume.select(axis, volume.shape[axis] // 2)
        show_labels(panel, image, num_phases, plane)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def view_volumes(**volumes):
    """Open the volumes as Napari label layers; LR layers are scaled to the
    last volume's grid."""
    import napari

    viewer = napari.Viewer()
    size = list(volumes.values())[-1].shape[0]
    for name, volume in volumes.items():
        scale = size / volume.shape[0]
        viewer.add_labels(
            volume.cpu().numpy(),
            name=name,
            scale=(scale,) * 3,
            translate=((scale - 1) / 2,) * 3,
        )
    viewer.dims.ndisplay = 3
    napari.run()
