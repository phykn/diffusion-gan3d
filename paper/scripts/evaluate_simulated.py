import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from paper.scripts.common import (
    cache_dir,
    cached,
    interface_density,
    mean_std,
    parse_args,
    tilt_summary,
    wall_minutes,
    write_results,
)
from paper.scripts.evaluate_sr import lr_agreement, upsample_linear, upsample_nearest
from src.api import SuperResolutionAPI
from src.axes import AXES, AXIS_NAMES, PLANES, PORE_PHASE, SIDE_PLANES
from src.config.io import resolve_path, shorten_path
from src.data.phases import encode_phases
from src.data.resize import downsample
from src.stats.sections import (
    compare_sections,
    label_sections,
    pick_sections,
    section_statistics,
    structure_score,
)
from src.stats.volume import (
    component_slopes,
    spanning_fractions,
    tilt_balance,
    tortuosity,
)
from src.storage import load_volume

DESCRIPTION = (
    "Evaluate a simulated sample's runs for the paper against its real 3D volumes. "
    "LR volumes are generated over the whole depth and width of the real volumes, "
    "placed over the coating depth by the depth input without a fraction target, "
    "and refined by SR. Both are "
    "compared with the real volumes on their own grid: LR with the real volumes "
    "area-downsampled to the LR grid, SR with them at source resolution. Writes "
    "<sample>-results.json to --out and caches the volumes in its cache/; "
    "--reuse recomputes the metrics from them."
)
# LR volumes to generate, and how many of them SR refines.
SAMPLES = 8
HR_SAMPLES = 4
SMOKE_SAMPLES = 2
GRAPHITE = 1
DEPTH_BANDS = 8


def main(argv=None):
    evaluate(parse_args(DESCRIPTION, "SR run directory.", argv))


def evaluate(args):
    run = args.run
    api = SuperResolutionAPI(run, args.device)
    lr_run = api.config.source.lr_run
    data = api.lr.config.data
    phases = data.num_phases
    cache = cache_dir(args.out, run, args.smoke)
    real = [load_volume(path).to(torch.uint8) for path in real_volume_paths(data)]
    if len(real) < 2:
        raise ValueError(
            f"need two or more real volumes to split, found {len(real)} beside "
            "the training slices."
        )
    real_low = [to_lr_grid(volume, data.scale, phases) for volume in real]
    probs = cached(
        cache / "lr.pt",
        args.reuse,
        lambda: [
            api.lr.generate_probs(shape=real_low[0].shape, seed=seed)
            for seed in range(SMOKE_SAMPLES if args.smoke else SAMPLES)
        ],
    )
    print(f"LR: {len(probs)} volumes of {tuple(real_low[0].shape)}")
    high = cached(
        cache / "hr.pt",
        args.reuse,
        lambda: [
            api.refine(volume, seed=seed)
            for seed, volume in enumerate(probs[:HR_SAMPLES])
        ],
    )
    print(f"SR: {len(high)} volumes of {tuple(high[0].shape)}")

    low = [volume.argmax(0).to(torch.uint8) for volume in probs]
    refined = probs[: len(high)]
    nearest = [upsample_nearest(volume, api.scale) for volume in refined]
    linear = [upsample_linear(volume, api.scale) for volume in refined]
    results = {
        "run": shorten_path(run),
        "lr_run": lr_run,
        "step": int(api.payload["step"]),
        "lr_step": int(api.payload["lr"]["step"]),
        "training_minutes": wall_minutes(run),
        "lr_training_minutes": wall_minutes(resolve_path(lr_run)),
        "real_volumes": len(real),
        "source_pixels_per_lr_voxel": data.scale,
        "lr": compare_volumes(low, real_low, phases),
        "sr": compare_volumes(high, real, phases)
        | {
            "lr_agreement": mean_std(
                [lr_agreement(*pair) for pair in zip(high, refined, strict=True)]
            )
        },
        "baselines": {
            "nearest": compare_volumes(nearest, real, phases),
            "linear": compare_volumes(linear, real, phases, full=False),
        },
    }
    write_results(args.out / f"{api.config.nickname}-results.json", results)


def real_volume_paths(data):
    """Ground-truth volumes saved beside the slices the sample trains on."""
    slices = resolve_path(data.images["xy"][0])
    paths = sorted((slices.parents[1] / "volumes").glob("*.tiff"))
    if not paths:
        raise FileNotFoundError(f"no real volumes beside {slices}.")
    return paths


def to_lr_grid(volume, scale, phases):
    """Real labels area-downsampled like training crops, ties broken at random."""
    shape = tuple(size // scale for size in volume.shape)
    probs = downsample(encode_phases(volume[None], phases), shape)[0]
    return label_sections(probs.movedim(0, 1)).argmax(1).to(torch.uint8)


def compare_volumes(volumes, real, phases, full=True):
    """Every measure of the generated volumes next to the real ones'."""

    def compare(measure):
        return pair([measure(v) for v in volumes], [measure(v) for v in real])

    def compare_axes(measure):
        """compare, for a measure that gives one value per axis."""
        generated, truth = ([measure(v) for v in items] for items in (volumes, real))
        return {
            name: pair([v[axis] for v in generated], [v[axis] for v in truth])
            for axis, name in enumerate(AXIS_NAMES)
        }

    def per_phase(comparison, measure):
        """comparison of a measure that takes the volume and the phase."""
        return {
            str(phase): comparison(lambda volume: measure(volume, phase))
            for phase in range(phases)
        }

    result = {
        "samples": len(volumes),
        "shape": list(volumes[0].shape),
        "sections": compare_planes(volumes, real, phases),
        "interface_density": compare(lambda volume: interface_density(volume, AXES)),
        "phase_fractions": per_phase(
            compare, lambda volume, phase: (volume == phase).float().mean()
        ),
        "profile": compare_profiles(volumes, real, phases),
    }
    if not full:
        return result
    return result | {
        "percolation": per_phase(
            compare_axes,
            lambda volume, phase: spanning_fractions((volume == phase).numpy()),
        ),
        "tortuosity_phase0": compare_axes(
            lambda volume: [
                tortuosity(volume, PORE_PHASE, axis, device="cpu") for axis in AXES
            ]
        ),
        "chord_mean": per_phase(
            compare_axes,
            lambda volume, phase: [mean_chord(volume, phase, axis) for axis in AXES],
        ),
        "largest_component": per_phase(compare, largest_component),
        "tilt_phase1": {
            "generated": describe_tilt(volumes),
            "real": describe_tilt(real),
        },
    }


def pair(generated, real):
    real = [float(value) for value in real]
    return {
        "generated": mean_std(generated),
        "real": mean_std(real),
        "real_values": real,
    }


def compare_planes(volumes, real, phases):
    """Section errors per plane against all real sections, on the scale of the
    errors between the real volumes themselves."""
    planes = {}
    for axis, name in enumerate(PLANES):
        reference, generated, first, others = (
            section_statistics(pick_sections(items, axis, phases))
            for items in (real, volumes, real[:1], real[1:])
        )
        errors = compare_sections(reference, generated)
        split = compare_sections(first, others)
        planes[name] = {
            "errors": errors._asdict(),
            "real_split": split._asdict(),
            "structure": structure_score(errors, split),
        }

    def mean_score(names):
        return float(np.mean([planes[name]["structure"] for name in names]))

    return {
        "planes": planes,
        "structure": mean_score(PLANES),
        "structure_xy": planes["xy"]["structure"],
        "structure_side": mean_score(SIDE_PLANES),
    }


def compare_profiles(volumes, real, phases):
    """Phase fractions per depth slice and in equal depth bands."""

    def profiles(items):
        """[volume, phase, z]"""
        return np.stack(
            [
                [(v == phase).float().mean((1, 2)).numpy() for phase in range(phases)]
                for v in items
            ]
        )

    def in_bands(values):
        return values.reshape(*values.shape[:2], DEPTH_BANDS, -1).mean(-1)

    fake, true = profiles(volumes), profiles(real)
    bands = in_bands(fake)
    return {
        "generated": fake.mean(0).tolist(),
        "generated_std": fake.std(0, ddof=1).tolist(),
        "real": true.mean(0).tolist(),
        "mean_abs_error": np.abs(fake.mean(0) - true.mean(0)).mean(1).tolist(),
        "bands": {
            "generated": bands.mean(0).tolist(),
            "generated_std": bands.std(0, ddof=1).tolist(),
            "real": in_bands(true).mean(0).tolist(),
        },
    }


def mean_chord(volume, phase, axis):
    """Mean length of the phase's runs along axis."""
    lines = np.moveaxis(np.asarray(volume) == phase, axis, -1)
    lines = lines.reshape(-1, lines.shape[-1])
    edges = np.diff(np.pad(lines, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    return float(lines.sum() / max((edges == 1).sum(), 1))


def largest_component(volume, phase):
    """Fraction of a phase in its largest 6-connected component."""
    components, count = ndi.label(volume.numpy() == phase)
    if not count:
        return 0.0
    sizes = np.bincount(components.ravel())[1:]
    return float(sizes.max() / sizes.sum())


def describe_tilt(volumes):
    labels = [volume.numpy() for volume in volumes]
    single = [tilt_balance([volume], GRAPHITE) for volume in labels]
    slopes = [component_slopes(volume, GRAPHITE) for volume in labels]
    return {
        name: tilt_summary(stats)
        | {
            "mean_abs": float(
                np.abs(np.concatenate([values[name] for values in slopes])).mean()
            ),
            "per_volume": [balance[name]["balance"] for balance in single],
        }
        for name, stats in tilt_balance(labels, GRAPHITE).items()
    }


if __name__ == "__main__":
    main()
