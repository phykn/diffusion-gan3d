import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from paper.scripts import anchors
from paper.scripts.common import (
    SAMPLES,
    SMOKE_SAMPLES,
    cache_dir,
    cached,
    connectivity,
    depth_origins,
    describe_crops,
    describe_volumes,
    load_config,
    make_reference,
    parse_args,
    read_evaluation,
    real_crops,
    run_generators,
    tilt_summary,
    training_image,
    wall_minutes,
    write_results,
)
from src.api import LowResolutionAPI
from src.config.io import shorten_path
from src.data.phases import encode_phases
from src.data.resize import resize_phases
from src.stats.sections import label_sections
from src.stats.volume import tilt_balance

DESCRIPTION = (
    "Evaluate one run's LR stage for the paper: structure over the exported "
    "steps and anchors. "
    "Writes lr-results.json to --out and caches the generated volumes in its "
    "cache/; --reuse recomputes the metrics from them without sampling."
)
SOLID = 1


def main(argv=None):
    evaluate(parse_args(DESCRIPTION, "LR run directory.", argv))


def evaluate(args):
    run = args.run
    samples = SMOKE_SAMPLES if args.smoke else SAMPLES
    config = load_config(run)
    final, weights = run_generators(run, "lr")
    cache = cache_dir(args.out, run, args.smoke)
    reference = make_reference(real_crops(config, config.data.lr_size))
    source = training_image(config)
    api = LowResolutionAPI(weights[final], args.device)

    results = {
        "run": shorten_path(run),
        "step": final,
        "training_minutes": wall_minutes(run),
        "guidance": api.settings.guidance,
        "real": describe_crops(reference) | {"tilt_phase1": real_tilt(source, config)},
        "evaluation": read_evaluation(run),
        "steps": {},
    }
    for step, export in sorted(weights.items()):
        volumes = cached(
            cache / f"step{step}.pt",
            args.reuse,
            lambda: generate_samples(export, args.device, samples),
        )
        print(f"step {step}: {len(volumes)} volumes")
        results["steps"][str(step)] = describe_step(
            volumes, reference, full=step == final
        )
    budget = anchors.SMOKE if args.smoke else anchors.FULL
    results["anchor"] = anchors.anchor_experiments(
        api, source, budget, cache, args.reuse
    )
    write_results(args.out / "lr-results.json", results)


def real_tilt(source, config):
    """Solid tilt balance of the whole training image on the LR grid."""
    data = config.data
    shape = tuple(n * data.lr_size // data.sr_size for n in source.shape)
    probs = encode_phases(torch.tensor(source)[None], data.num_phases)
    labels = label_sections(resize_phases(probs, shape)).argmax(1)
    return tilt_summary(tilt_balance([labels.numpy()], SOLID)["yx"])


def generate_samples(export, device, count):
    model = LowResolutionAPI(export, device)
    origins = depth_origins(model.config)[:count]
    return [
        model.generate(seed=seed, depth_origin=origin)
        for seed, origin in enumerate(origins)
    ]


def describe_step(volumes, reference, full):
    summary, _ = describe_volumes(volumes, reference)
    if not full:
        return summary
    phase0 = summary["phase0_fraction"]["mean"]
    tilt = tilt_balance([volume.numpy() for volume in volumes], SOLID)
    return (
        summary
        | {
            "two_point_from_fraction": fraction_offset_error(
                reference.statistics.two_point, phase0
            )
        }
        | connectivity(volumes)
        | {"tilt_phase1": {name: tilt_summary(stats) for name, stats in tilt.items()}}
    )


def fraction_offset_error(two_point, phase0):
    """Two-point error a phase-fraction change alone would cause.

    Keeps the real normalized correlation (S2 - p^2) / (p - p^2) of each phase
    and moves only its fraction p, so the result is the part of the two-point
    error explained by the fraction offset.
    """
    errors = []
    for curves in two_point:
        moved = []
        for curve, target in zip(curves, (phase0, 1 - phase0), strict=True):
            p = curve[0]
            shape = (curve - p * p) / (p - p * p)
            moved.append(target * target + (target - target * target) * shape)
        errors.append(float((torch.stack(moved) - curves).abs().mean()))
    return float(np.mean(errors))


if __name__ == "__main__":
    main()
