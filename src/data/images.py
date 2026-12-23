from dataclasses import dataclass
from functools import cache

import numpy as np
from PIL import Image

from src.axes import PLANES


@dataclass(frozen=True)
class PlaneImages:
    """One plane's label images and their files, grouped by folder."""

    paths: tuple
    images: tuple

    def files(self):
        """(path, image) of every folder in turn."""
        for paths, images in zip(self.paths, self.images):
            yield from zip(paths, images)


def load_images(folders_by_plane, num_phases):
    @cache  # Planes may share a folder.
    def read_folder(folder):
        paths = list_images(folder)
        return paths, tuple(read_labels(path, num_phases) for path in paths)

    planes = {}
    for plane in PLANES:
        if plane not in folders_by_plane:
            continue
        folders = [folder.resolve() for folder in folders_by_plane[plane]]
        if len(set(folders)) != len(folders):
            raise ValueError(f"{plane} folders must not contain duplicates.")
        planes[plane] = PlaneImages(*zip(*map(read_folder, folders)))
    return planes


def list_images(folder):
    """The image files directly in folder, by name."""
    if not folder.is_dir():
        raise FileNotFoundError(f"image folder does not exist: {folder}")
    paths = tuple(
        sorted(
            path
            for path in folder.iterdir()
            if path.is_file()
            and path.suffix.lower() in {".png", ".tif", ".tiff", ".bmp", ".pgm"}
        )
    )
    if not paths:
        raise ValueError(f"image folder contains no images: {folder}")
    return paths


def read_labels(path, num_phases=None):
    """A label image [H, W], uint8; with num_phases its labels must be below it."""
    try:
        with Image.open(path) as image:
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError(f"training images must contain one 2D frame: {path}")
            labels = np.asarray(image)
    except OSError as error:
        raise ValueError(f"cannot read image {path}: {error}") from error
    if labels.ndim != 2:
        raise ValueError(f"training images must be two-dimensional: {path}")
    if labels.dtype != np.uint8:
        raise ValueError(f"training images must use uint8 labels: {path}")
    if num_phases is not None and (largest := int(labels.max())) >= num_phases:
        raise ValueError(
            f"phase labels must be in [0, {num_phases - 1}], found {largest}: {path}"
        )
    return labels


def infer_num_phases(planes):
    """The largest label plus one; every smaller label must appear somewhere."""
    label_seen = np.zeros(256, dtype=bool)
    largest, largest_path = -1, None
    for plane in planes.values():
        for path, image in plane.files():
            labels = np.unique(image)
            label_seen[labels] = True
            if labels[-1] > largest:
                largest, largest_path = int(labels[-1]), path
    missing = np.flatnonzero(~label_seen[:largest])
    if missing.size:
        raise ValueError(
            f"label {missing[0]} never appears below the largest label {largest}; "
            "use labels 0..K-1, or set num_phases to keep an unused phase. "
            f"Largest label in: {largest_path}"
        )
    return largest + 1
