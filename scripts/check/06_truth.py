import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.check.common import (
    add_depth_arguments,
    add_device_argument,
    add_out_argument,
    add_run_argument,
    add_seed_argument,
    depth_options,
    find_export,
    non_negative_int,
    positive_float,
    positive_int,
    prepare_output,
    write_json,
)
from src.api import SuperResolutionAPI
from src.axes import AXES, AXIS_NAMES, PORE_PHASE
from src.console import emit, metric, path_field, section, status
from src.stats.labels import phase_fractions, tooth_rate
from src.stats.volume import tortuosity
from src.storage import load_volume, save_volume


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare generated HR volumes with real 3D volumes: phase "
        "fractions, one-voxel teeth and tortuosity along z, y and x."
    )
    add_run_argument(parser, "sr")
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
    add_depth_arguments(parser)
    add_seed_argument(parser)
    add_out_argument(parser)
    add_device_argument(parser)
    check_truth(parser.parse_args(argv))


def check_truth(args):
    section("Real 3D check")
    out = prepare_output(args, __file__)
    weight = find_export(args.run, "sr")
    path_field("SR weights", weight)
    api = SuperResolutionAPI(weight, args.device)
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
        for block in real_blocks(path, shape, depth["depth_origin"])
    ]

    generated = []
    for index in range(args.samples):
        status(f"Generated volume {index + 1}/{args.samples}")
        seed = args.seed + index
        low = api.lr.generate_probs(blocks=args.blocks, seed=seed, **depth)
        volume = api.refine(low, seed=seed, **depth)
        save_volume(volume, out / f"hr_{index:03d}.tiff")
        generated.append(describe(volume.numpy(), args.phase, api.num_phases))

    report = {
        "sr_weights": str(weight),
        "real": [str(path.resolve()) for path in args.real],
        "shape": list(shape),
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
    path_field("Report", write_json(out / "report.json", report))
    show(report)


def real_blocks(path, shape, origin):
    """Blocks of shape from a real volume, side by side in y and x, at the
    depth of the generated volumes."""
    volume = np.asarray(load_volume(path))
    top = round(origin)
    depth, height, width = shape
    if top < 0 or any(
        size < needed for size, needed in zip(volume.shape, (top + depth, *shape[1:]))
    ):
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
    for axis, name in zip(AXES, AXIS_NAMES):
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
    sides = {}
    for name, volumes in (("generated", generated), ("real", real)):
        taus = [volume["tortuosity"][axis] for volume in volumes]
        found = np.array([tau for tau in taus if tau is not None])
        sides[name] = {
            "mean": float(found.mean()) if len(found) else None,
            "sem": float(found.std(ddof=1) / len(found) ** 0.5)
            if len(found) > 1
            else None,
            "no_result": len(taus) - len(found),
        }
    result = {**sides, "error_percent": None, "error_sem": None, "passed": False}
    fake, truth = sides["generated"], sides["real"]
    if fake["mean"] is None or truth["mean"] is None:
        return result
    result["error_percent"] = 100 * (fake["mean"] / truth["mean"] - 1)
    if fake["sem"] is not None and truth["sem"] is not None:
        result["error_sem"] = 100 * math.hypot(fake["sem"], truth["sem"])
        result["error_sem"] /= truth["mean"]
    result["passed"] = abs(result["error_percent"]) <= tolerance and not (
        fake["no_result"] or truth["no_result"]
    )
    return result


def show(report):
    def mean(side, key):
        return np.mean([volume[key] for volume in report[side]], axis=0)

    section("Generated vs real")
    for phase, (fake, real) in enumerate(
        zip(mean("generated_volumes", "fractions"), mean("real_blocks", "fractions"))
    ):
        metric(f"Phase {phase} fraction", f"{fake:.3f} vs {real:.3f}")
    for name, fake, real in zip(
        AXIS_NAMES, mean("generated_volumes", "teeth"), mean("real_blocks", "teeth")
    ):
        metric(f"Teeth {name}", f"{fake:.3f} vs {real:.3f}")
    for name, axis in report["tortuosity"].items():
        missing = axis["generated"]["no_result"], axis["real"]["no_result"]
        if axis["error_percent"] is None:
            metric(f"Tortuosity {name}", "no result")
            continue
        sem = "" if axis["error_sem"] is None else f" ±{axis['error_sem']:.1f}"
        note = f", no result for {missing[0]} vs {missing[1]}" if any(missing) else ""
        metric(
            f"Tortuosity {name}",
            f"{axis['generated']['mean']:.3f} vs {axis['real']['mean']:.3f} "
            f"({axis['error_percent']:+.1f}%{sem}{note}) "
            f"{'ok' if axis['passed'] else 'off'}",
        )
    emit()


if __name__ == "__main__":
    main()
