import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from paper.scripts.common import (
    cache_dir,
    load_config,
    mean_std,
    pore_tortuosity,
    write_results,
)
from paper.scripts.evaluate_simulated import largest_component, mean_chord
from src.axes import AXES, AXIS_NAMES, PLANES
from src.cli import add_device_argument
from src.config.io import resolve_path
from src.data.images import load_images
from src.data.phases import encode_phases
from src.device import check_device
from src.storage import load_volume

DESCRIPTION = (
    "Compare an evaluate_simulated.py result with simulated volumes that supplied no "
    "training section (scripts/simul/run.py with another seed): pore tortuosity, "
    "mean chords, the largest component of every phase, and how closely the "
    "best-matching training section resembles a section. Writes "
    "<sample>-heldout.json beside the result."
)
# Evenly spaced sections of each volume compared with the training sections.
SECTIONS_PER_PLANE = 8


def main(argv=None):
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument(
        "--results", type=Path, required=True, help="<sample>-results.json to compare."
    )
    parser.add_argument(
        "--volumes", type=Path, required=True, help="Folder of the held-out TIFFs."
    )
    add_device_argument(parser)
    args = parser.parse_args(argv)
    evaluate(args.results, args.volumes, check_device(args.device))


def evaluate(results, folder, device):
    paths = sorted(folder.glob("*.tiff"))
    if len(paths) < 2:
        raise SystemExit(f"need two or more held-out volumes in {folder}.")
    generated = json.loads(results.read_text(encoding="utf-8"))
    phases = len(generated["sr"]["phase_fractions"])
    real = [load_volume(path).to(torch.uint8) for path in paths]
    measured = [describe(volume, phases) for volume in real]
    run = resolve_path(generated["run"])
    volumes = torch.load(cache_dir(results.parent, run) / "hr.pt", weights_only=True)
    training = load_config(run).data.images
    heldout = {key: [row[key] for row in measured] for key in measured[0]}
    comparison = {
        name: {
            source: compare_means(
                values["tortuosity_phase0"][name]["generated"],
                values["samples"],
                heldout[f"tortuosity_{name}"],
            )
            for source, values in (
                ("sr", generated["sr"]),
                ("nearest", generated["baselines"]["nearest"]),
            )
        }
        for name in AXIS_NAMES
    }
    write_results(
        results.with_name(results.name.replace("-results", "-heldout")),
        {
            "run": generated["run"],
            "volumes": [path.name for path in paths],
            "heldout": heldout,
            "tortuosity_error": comparison,
            "closest_training_match": {
                "generated": closest_matches(volumes, training, phases, device),
                "heldout": closest_matches(real, training, phases, device),
            },
        },
    )


def describe(volume, phases):
    row = {
        f"tortuosity_{name}": tau
        for name, tau in zip(AXIS_NAMES, pore_tortuosity(volume), strict=True)
    }
    for phase in range(phases):
        row[f"fraction_{phase}"] = float((volume == phase).float().mean())
        row[f"largest_component_{phase}"] = largest_component(volume, phase)
        for axis, name in zip(AXES, AXIS_NAMES, strict=True):
            row[f"chord_{phase}_{name}"] = mean_chord(volume, phase, axis)
    return row


def closest_matches(volumes, training, phases, device):
    """Per plane, the voxel agreement of a section's central patch (half the
    volume wide) with the best-matching place in any training section, over all
    shifts and the flips used in training."""
    folders = {
        plane: [resolve_path(folder) for folder in paths]
        for plane, paths in training.items()
    }
    images = load_images(folders, phases)
    result = {}
    for axis, plane in enumerate(PLANES):
        labels = np.stack([image for _, image in images[plane].files()])
        sections = encode_phases(torch.from_numpy(labels), phases)
        spectrum = torch.fft.rfft2(sections.to(device))
        flips = ((), (2,), (1,), (1, 2)) if plane == "xy" else ((), (2,))
        result[plane] = mean_std(
            [
                max(
                    best_agreement(spectrum, patch.flip(flip), sections.shape[2:])
                    for flip in flips
                )
                for patch in central_patches(volumes, axis, phases, device)
            ]
        )
    return result


def central_patches(volumes, axis, phases, device):
    for volume in volumes:
        stack = volume.movedim(axis, 0)
        size = len(stack)
        inner = slice(size // 4, size // 4 + size // 2)
        for index in np.linspace(0, size - 1, SECTIONS_PER_PLANE + 2)[1:-1]:
            section = stack[int(index), inner, inner]
            yield encode_phases(section[None], phases)[0].to(device)


def best_agreement(spectrum, patch, shape):
    """Highest agreement of a one-hot patch over all positions inside the sections
    of the given shape, by cross-correlation with their spectrum."""
    overlap = torch.fft.irfft2(
        (spectrum * torch.fft.rfft2(patch, s=shape).conj()).sum(1), s=shape
    )
    height, width = patch.shape[1:]
    inside = overlap[:, : shape[0] - height + 1, : shape[1] - width + 1]
    return float(inside.max()) / (height * width)


def compare_means(generated, count, real):
    """The gap of the generated mean in percent of the real mean, and its
    standard error from the spread between volumes on both sides."""
    truth = float(np.mean(real))
    variance = generated["std"] ** 2 / count + np.var(real, ddof=1) / len(real)
    return {
        "error_percent": 100 * (generated["mean"] / truth - 1),
        "error_sem": 100 * math.sqrt(variance) / truth,
    }


if __name__ == "__main__":
    main()
