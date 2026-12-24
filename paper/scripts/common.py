"""What the paper scripts share: flags, cached volumes, run logs and the
measures of volumes against real crops."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from src.axes import AXES, AXIS_NAMES, PLANES, PORE_PHASE
from src.cli import add_device_argument
from src.config.build import build_config
from src.config.io import PROJECT_ROOT, load_yaml, resolve_path
from src.data.images import list_images, read_labels
from src.data.phases import encode_phases
from src.data.resize import resize_phases
from src.export import read_export
from src.stats.sections import (
    SectionErrors,
    SectionStatistics,
    compare_sections,
    half_split_errors,
    label_sections,
    pick_sections,
    section_statistics,
    structure_score,
)
from src.stats.volume import spanning_fractions, tortuosity
from src.storage import torch_save

# Independent of the training evaluation's reference crops (seed 0), so the
# evaluation here does not reuse the crops logged during training.
REAL_SEED = 1
REAL_CROPS = 128
# LR volumes per step; SR refines the volumes of the same LR seeds.
SAMPLES = 16
SMOKE_SAMPLES = 2


class Reference(NamedTuple):
    """The real sections that volumes are compared with."""

    sections: torch.Tensor
    statistics: SectionStatistics
    noise: SectionErrors


# Flags and results -------------------------------------------------------


def parse_args(description, run_help, argv=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--run", type=Path, required=True, help=run_help)
    add_device_argument(parser)
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Recompute the metrics from cached volumes instead of sampling them.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Result folder (default: checks/rebuild/<run folder name>/); "
        "volumes are cached by run path under cache/.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Few volumes, seeds and anchor cases, for tiny test runs; the "
        "external anchor is cropped at the image's top-left corner.",
    )
    args = parser.parse_args(argv)
    args.run = args.run.resolve()
    if args.out is None:
        args.out = PROJECT_ROOT / "checks" / "rebuild" / args.run.name
    args.out.mkdir(parents=True, exist_ok=True)
    return args


def cache_dir(root, run, smoke=None):
    """The folder of a run's cached volumes. Smoke and full volumes do not mix;
    smoke=None only looks the folder up."""
    run = run.resolve()
    identity = sha256(str(run).encode("utf-8")).hexdigest()[:16]
    directory = root / "cache" / f"{run.name}-{identity}"
    directory.mkdir(parents=True, exist_ok=True)
    if smoke is None:
        return directory
    marker = directory / "SMOKE"
    if marker.exists() != smoke and any(directory.glob("*.pt")):
        kind = "full" if smoke else "--smoke"
        raise SystemExit(f"{directory} holds {kind} volumes; pass another --out.")
    if smoke:
        marker.touch()
    else:
        marker.unlink(missing_ok=True)
    return directory


def cached(path, reuse, make):
    if reuse and path.is_file():
        return torch.load(path, weights_only=True)
    value = make()
    torch_save(value, path)
    return value


def write_results(path, results):
    path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Results: {path}")


# Runs --------------------------------------------------------------------


def load_config(run):
    return build_config(load_yaml(run / "train.yaml"))


def run_generators(run, stage):
    """The run's exported step and its EMA exports by step: the archived
    checkpoints and generator.pt, the last EMA."""
    final = run / "generator.pt"
    step = int(read_export(final, stage)["step"])
    paths = sorted((run / "checkpoints").glob("generator_*.pt"))
    exports = {int(path.stem.split("_")[1]): path for path in paths}
    return step, exports | {step: final}


def read_metrics(run):
    """The run's TensorBoard scalars, one row per step; NaN becomes None."""
    rows = {}
    for tag, event in _read_events(run):
        row = rows.setdefault(event.step, {"step": event.step})
        row[tag] = None if math.isnan(event.value) else event.value
    return [rows[step] for step in sorted(rows)]


def read_evaluation(run):
    """The evaluation/* scores logged at every export, one row per step."""
    prefix = "evaluation/"
    return [
        {"step": row["step"]}
        | {
            tag.removeprefix(prefix): value
            for tag, value in row.items()
            if tag.startswith(prefix)
        }
        for row in read_metrics(run)
        if prefix + "structure" in row
    ]


def wall_minutes(run):
    times = [event.wall_time for _, event in _read_events(run)]
    return (max(times) - min(times)) / 60


def _read_events(run):
    log_dir = str(run / "tensorboard")
    events = EventAccumulator(log_dir, size_guidance={"scalars": 0}).Reload()
    for tag in events.Tags()["scalars"]:
        for event in events.Scalars(tag):
            yield tag, event


# Real crops --------------------------------------------------------------


def training_image(config):
    """The first xy image, which the paper's crops come from."""
    return read_labels(list_images(resolve_path(config.data.images["xy"][0]))[0])


def depth_origins(config):
    """The top source rows of the evaluated volumes, evenly over the image. The
    model follows depth, so volumes and real crops must cover the same depths."""
    last = config.data.depth_extent - config.data.sr_size
    return np.linspace(0, last, SAMPLES).round().astype(int).tolist()


def real_crops(config, patch_size):
    """Crops of the training image on a patch_size grid, one-hot: at the depths of
    the evaluated volumes, from random columns."""
    labels = training_image(config)
    size = config.data.sr_size
    rng = np.random.RandomState(REAL_SEED)
    origins = depth_origins(config)
    crops = []
    for index in range(REAL_CROPS):
        # Neighbours share a depth, so the halves of a split (even, odd) do too.
        top = origins[index // 2 % len(origins)]
        left = int(rng.randint(0, labels.shape[1] - size + 1))
        crops.append(labels[top : top + size, left : left + size])
    probs = encode_phases(torch.from_numpy(np.stack(crops)), config.data.num_phases)
    return label_sections(resize_phases(probs, (patch_size,) * 2))


def make_reference(sections):
    return Reference(
        sections, section_statistics(sections), half_split_errors(sections)
    )


# Measures ----------------------------------------------------------------


def describe_crops(reference):
    labels = reference.sections.argmax(1)
    return {
        "crops": len(labels),
        "phase0_fraction": mean_std((labels == PORE_PHASE).float().mean((1, 2))),
        "interface_density": mean_std(
            [interface_density(image, (0, 1)) for image in labels]
        ),
        "half_split_errors": reference.noise._asdict(),
    }


def describe_volumes(volumes, reference):
    """The summary of generated volumes against the reference, and the separate
    regions of each phase per section pixel."""
    phases = reference.sections.shape[1]
    planes, scores, clusters = {}, [], []
    for axis, plane in enumerate(PLANES):
        generated = section_statistics(pick_sections(volumes, axis, phases))
        errors = compare_sections(reference.statistics, generated)
        planes[plane] = errors._asdict()
        scores.append(structure_score(errors, reference.noise))
        clusters.append(generated.clusters[0])
    summary = {
        "samples": len(volumes),
        "planes": planes,
        "structure": float(np.mean(scores)),
        "phase0_fraction": mean_std(
            [(volume == PORE_PHASE).float().mean() for volume in volumes]
        ),
        "interface_density": mean_std(
            [interface_density(volume, AXES) for volume in volumes]
        ),
    }
    return summary, np.mean(clusters, 0).tolist()


def connectivity(volumes):
    """Percolation of both phases and tortuosity of the pores along every axis."""
    percolation = {
        f"percolation_phase{phase}": [
            spanning_fractions((volume == phase).numpy()) for volume in volumes
        ]
        for phase in (0, 1)
    }
    taus = [
        [tortuosity(volume, PORE_PHASE, axis, device="cpu") for axis in AXES]
        for volume in volumes
    ]
    return {
        key: {
            name: mean_std(column)
            for name, column in zip(AXIS_NAMES, np.transpose(values), strict=True)
        }
        for key, values in (percolation | {"tortuosity_phase0": taus}).items()
    }


def tilt_summary(stats):
    """The figures of a tilt_balance entry that the paper reports."""
    return {key: stats[key] for key in ("count", "balance", "mean", "sem")}


def interface_density(labels, axes):
    """Share of neighbouring cells that differ, averaged over the axes."""
    changes = []
    for axis in axes:
        slices = labels.movedim(axis, 0)
        changes.append((slices[1:] != slices[:-1]).float().mean())
    return float(torch.stack(changes).mean())


def mean_std(values):
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
    }
