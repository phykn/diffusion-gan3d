from dataclasses import dataclass

import numpy as np
import tifffile
import yaml
from PIL import Image

from scripts.simul.src.anode import GRAPHITE, SILICON, check_anode, pack_anode
from scripts.simul.src.packing import vf_profile
from scripts.simul.src.particles import BIG, SMALL, check_particles, pack_particles
from src.axes import AXES
from src.config.io import resolve_path

PALETTE = [0, 0, 0, 140, 140, 140, 255, 255, 255] + [0, 0, 0] * 253


@dataclass(frozen=True)
class Export:
    volumes: tuple
    slices: dict
    measured: tuple
    targets: dict


def generate(cfg):
    """Write the volumes, their slices and simulation.yaml of a config."""
    output = cfg["output"]
    kind, geometry, pack_volume, phases = prepare_geometry(cfg["geometry"])
    count = output["count"]
    seed = output.get("seed")
    if type(count) is not int or count < 1:
        raise ValueError("output count must be a positive integer.")
    if seed is not None and (type(seed) is not int or seed < 0):
        raise ValueError("output seed must be a non-negative integer or null.")
    root = resolve_path(output["data_dir"])
    volume_dir, slice_dirs = make_folders(root)

    rng = np.random.default_rng(seed)
    targets = {
        name: float(vf_profile(geometry["size"], 0, geometry[name]).mean())
        for name in phases
    }
    volumes, measured = [], []
    slices = {axis: [] for axis in AXES}
    for index in range(count):
        volume = pack_volume(**geometry, rng=rng)
        stem = f"volume_{index:03d}"
        path = volume_dir / f"{stem}.tiff"
        tifffile.imwrite(path, volume)
        volumes.append(path)
        fractions = {
            name: float((volume == label).mean()) for name, label in phases.items()
        }
        measured.append(fractions)
        for axis, folder in slice_dirs.items():
            slices[axis].extend(write_slices(volume, axis, folder, stem))

    manifest = {
        "geometry": {"kind": kind, **geometry},
        "depth_axis": "z",
        "count": count,
        "seed": seed,
        "measured": measured,
    }
    (root / "simulation.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )
    return Export(
        tuple(volumes),
        {axis: tuple(paths) for axis, paths in slices.items()},
        tuple(measured),
        targets,
    )


def prepare_geometry(values):
    """(kind, full geometry, packing function, {fraction key: label})."""
    values = dict(values)
    kind = values.pop("kind", "particles")
    if kind == "particles":
        geometry = {"big_elongation": 1.0, **values}
        check_particles(**geometry)
        return kind, geometry, pack_particles, {"big_vf": BIG, "small_vf": SMALL}
    if kind == "anode":
        geometry = {"size_spread": 0.0, "min_section": 0, **values}
        check_anode(**geometry)
        return (
            kind,
            geometry,
            pack_anode,
            {"graphite_vf": GRAPHITE, "silicon_vf": SILICON},
        )
    raise ValueError("geometry kind must be one of ['anode', 'particles'].")


def make_folders(root):
    """volumes/ and slices/<axis>/ in root, which must hold no files yet."""
    volume_dir = root / "volumes"
    slice_dirs = {axis: root / "slices" / str(axis) for axis in AXES}
    folders = (volume_dir, *slice_dirs.values())
    for folder in folders:
        if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
            raise FileExistsError(f"output directory is not empty: {folder}")
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
    return volume_dir, slice_dirs


def write_slices(volume, axis, folder, stem):
    for index, labels in enumerate(np.moveaxis(volume, axis, 0)):
        path = folder / f"{stem}_{axis}_{index:03d}.png"
        image = Image.fromarray(labels)
        image.putpalette(PALETTE)
        image.save(path)
        yield path
