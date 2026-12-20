import argparse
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
    positive_int,
    prepare_output,
    write_json,
)
from src.api import LowResolutionAPI
from src.axes import PORE_PHASE
from src.console import emit, paint, path_field, section, status
from src.stats.volume import TILT_PAIRS, tilt_balance
from src.storage import load_volume


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare the signed particle tilt balance of generated and real "
        "volumes."
    )
    add_run_argument(parser, "lr")
    parser.add_argument(
        "--real",
        type=Path,
        nargs="*",
        default=[],
        help="Real TIFF volumes at the source resolution.",
    )
    parser.add_argument(
        "--samples",
        type=positive_int,
        default=6,
        help="Volumes to generate (default: 6).",
    )
    add_depth_arguments(parser)
    add_seed_argument(parser)
    add_out_argument(parser)
    add_device_argument(parser)
    check_tilt(parser.parse_args(argv))


def check_tilt(args):
    section("Particle tilt check")
    out = prepare_output(args, __file__)

    weight = find_export(args.run, "lr")
    path_field("Weights", weight)
    api = LowResolutionAPI(weight, args.device)
    generated = generate_volumes(api, args)
    # Compare the same depths of the real volumes, whose row 0 is the coating
    # surface, subsampled to the LR voxel.
    stride = round(api.pixels_per_voxel)
    depths = source_depths(api, depth_options(args)["depth_origin"], len(generated[0]))
    real = [
        load_labels(path)[depths][::stride, ::stride, ::stride] for path in args.real
    ]

    phases = sorted(
        {int(p) for volume in generated + real for p in np.unique(volume)}
        - {PORE_PHASE}
    )
    report = {"phases": {}}
    for phase in phases:
        entry = {"generated": tilt_balance(generated, phase)}
        if real:
            entry["real"] = tilt_balance(real, phase)
        report["phases"][phase] = entry
        print_phase(phase, entry)
    emit()
    path_field("Report", write_json(out / "report.json", report))


def load_labels(path):
    return np.asarray(load_volume(path))


def generate_volumes(api, args):
    volumes = []
    status(f"Generating {args.samples} samples")
    for index in range(args.samples):
        volumes.append(
            api.generate(seed=args.seed + index, **depth_options(args)).numpy()
        )
        emit(paint(f"  sample {index + 1}/{args.samples} done", "dim"))
    return volumes


def source_depths(api, origin, depth):
    """Source z pixels from origin covered by depth LR voxels; row 0 is the
    coating surface."""
    start = max(0, round(origin))
    return slice(start, start + round(depth * api.pixels_per_voxel))


def print_phase(phase, entry):
    section(f"Phase {phase}")
    emit(paint("  +/- = tilted fraction, balance = + minus -", "dim"))
    for name in TILT_PAIRS:
        for source, stats in entry.items():
            s = stats[name]
            emit(
                f"  d{name[0]}/d{name[1]} {source:9s} n={s['count']:4d}  "
                f"+{s['positive']:5.0%} -{s['negative']:5.0%}  "
                f"balance {s['balance']:+.2f}  mean {s['mean']:+.3f}±{s['sem']:.3f}"
            )


if __name__ == "__main__":
    main()
