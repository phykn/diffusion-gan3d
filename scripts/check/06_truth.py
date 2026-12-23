import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.check.common import (
    add_run_arguments,
    depth_options,
    load_api,
    write_json,
)
from src.axes import AXES, AXIS_NAMES, PORE_PHASE
from src.cli import non_negative_int, positive_float, positive_int
from src.console import emit, metric, path_field, section, status
from src.stats.labels import phase_fractions, tooth_rate
from src.stats.volume import tortuosity
from src.storage import load_volume, save_volume


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare generated HR volumes with real 3D volumes: phase "
        "fractions, one-voxel teeth and tortuosity along z, y and x."
    )
    parser.add_argument(
        "--real",
        type=Path,
        nargs="+",
        required=True,
        help="Real label TIFF volumes at the source resolution, z = 0 at the surface.",
    )
    parser.add_argument(
        "--samples",
        type=positive_int,
        default=8,
        help="Volumes to generate (default: 8).",
    )
    parser.add_argument(
        "--blocks",
        type=positive_int,
        nargs=3,
        metavar=("D", "H", "W"),
        help="LR blocks per axis, as in 02 (default: 1 1 1).",
    )
    parser.add_argument(
        "--phase",
        type=non_negative_int,
        default=PORE_PHASE,
        help=f"Transport phase (default: {PORE_PHASE}). An axis passes only if the "
        "phase crosses every volume.",
    )
    parser.add_argument(
        "--tolerance",
        type=positive_float,
        default=5.0,
        help="Largest acceptable tortuosity error in percent (default: 5).",
    )
    add_run_arguments(parser, "sr")
    check_truth(parser.parse_args(argv))


def check_truth(args):
    section("Real 3D check")
    api = load_api(args, __file__, "sr")
    if args.phase >= api.num_phases:
        raise SystemExit(f"--phase must be below {api.num_phases}.")
    depth = depth_options(args)
    plan = api.lr.plan(blocks=args.blocks)
    shape = tuple(size * api.scale for size in plan.output_shape)
    # The real volumes come first: a wrong size or label fails before generation.
    status("Measuring the real blocks")
    real = [
        describe(block, args.phase, api.num_phases)
        for path in args.real
        for block in cut_blocks(path, shape, depth["depth_origin"])
    ]
    generated = []
    for index in range(args.samples):
        status(f"Generated volume {index + 1}/{args.samples}")
        seed = args.seed + index
        low = api.lr.generate_probs(blocks=args.blocks, seed=seed, **depth)
        volume = api.refine(low, seed=seed, **depth)
        save_volume(volume, args.out / f"hr_{index:03d}.tiff")
        generated.append(describe(volume.numpy(), args.phase, api.num_phases))
    report = {
        "sr_weights": str(args.weight),
        "real": [str(path.resolve()) for path in args.real],
        "shape": shape,
        "phase": args.phase,
        "seed": args.seed,
        "tolerance_percent": args.tolerance,
        "generated_volumes": generated,
        "real_blocks": real,
        "tortuosity": {
            name: compare_axis(generated, real, axis, args.tolerance)
            for axis, name in enumerate(AXIS_NAMES)
        },
    }
    path_field("Report", write_json(args.out / "report.json", report))
    print_report(report)


def cut_blocks(path, shape, origin):
    """Blocks of shape from a real volume, side by side in y and x, at the
    depth of the generated volumes."""
    volume = load_volume(path).numpy()
    depth, height, width = shape
    top = round(origin)
    needed = (top + depth, height, width)
    if top < 0 or any(np.less(volume.shape, needed)):
        raise SystemExit(
            f"{path} {volume.shape} does not hold a {shape} block at depth {top}."
        )
    return [
        volume[top : top + depth, y : y + height, x : x + width]
        for y in range(0, volume.shape[1] - height + 1, height)
        for x in range(0, volume.shape[2] - width + 1, width)
    ]


def describe(volume, phase, num_phases):
    # One axis the solver cannot settle must not lose the other results.
    taus, unsolved = [], []
    for axis, name in enumerate(AXIS_NAMES):
        try:
            tau = tortuosity(volume, phase, axis, device="cpu")
        except RuntimeError as error:
            status(f"Tortuosity {name}: {error}")
            unsolved.append(name)
            tau = math.inf
        taus.append(tau)
    return {
        "fractions": phase_fractions(volume, num_phases).tolist(),
        "teeth": [tooth_rate(volume, axis) for axis in AXES],
        # None: the phase does not cross the volume, or the axis is unsolved.
        "tortuosity": [tau if math.isfinite(tau) else None for tau in taus],
        "unsolved": unsolved,
    }


def compare_axis(generated, real, axis, tolerance):
    """Mean tortuosity of both sides and their gap in percent of the real mean,
    with the standard error of that gap."""
    fake = summarize([volume["tortuosity"][axis] for volume in generated])
    truth = summarize([volume["tortuosity"][axis] for volume in real])
    error = error_sem = None
    passed = False
    if fake["mean"] is not None and truth["mean"] is not None:
        error = 100 * (fake["mean"] / truth["mean"] - 1)
        if fake["sem"] is not None and truth["sem"] is not None:
            error_sem = 100 * math.hypot(fake["sem"], truth["sem"]) / truth["mean"]
        missing = fake["no_result"] + truth["no_result"]
        passed = abs(error) <= tolerance and not missing
    return {
        "generated": fake,
        "real": truth,
        "error_percent": error,
        "error_sem": error_sem,
        "passed": passed,
    }


def summarize(taus):
    found = np.array([tau for tau in taus if tau is not None])
    count = len(found)
    return {
        "mean": float(found.mean()) if count else None,
        "sem": float(found.std(ddof=1) / count**0.5) if count > 1 else None,
        "no_result": len(taus) - count,
    }


def print_report(report):
    def compare_means(key, names, title):
        fake, real = (
            np.mean([volume[key] for volume in report[side]], axis=0)
            for side in ("generated_volumes", "real_blocks")
        )
        for name, *means in zip(names, fake, real, strict=True):
            metric(title.format(name), "{:.3f} vs {:.3f}".format(*means))

    section("Generated vs real")
    phases = range(len(report["real_blocks"][0]["fractions"]))
    compare_means("fractions", phases, "Phase {} fraction")
    compare_means("teeth", AXIS_NAMES, "Teeth {}")
    for name, result in report["tortuosity"].items():
        metric(f"Tortuosity {name}", format_tortuosity(result))
    emit()


def format_tortuosity(result):
    if result["error_percent"] is None:
        return "no result"
    fake, real = result["generated"], result["real"]
    sem = "" if result["error_sem"] is None else f" ±{result['error_sem']:.1f}"
    note = ""
    if fake["no_result"] or real["no_result"]:
        note = f", no result for {fake['no_result']} vs {real['no_result']}"
    return (
        f"{fake['mean']:.3f} vs {real['mean']:.3f} "
        f"({result['error_percent']:+.1f}%{sem}{note}) "
        f"{'ok' if result['passed'] else 'off'}"
    )


if __name__ == "__main__":
    main()
