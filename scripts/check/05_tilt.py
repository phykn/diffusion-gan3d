import argparse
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
from src.axes import PORE_PHASE, SLOPE_AXES
from src.cli import positive_int
from src.console import emit, paint, path_field, section, status
from src.stats.volume import tilt_balance
from src.storage import load_volume


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare the signed particle tilt balance of generated and real "
        "volumes."
    )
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
    add_run_arguments(parser, "lr")
    check_tilt(parser.parse_args(argv))


def check_tilt(args):
    section("Particle tilt check")
    api = load_api(args, __file__, "lr")
    generated = generate_volumes(api, args)
    volumes = {"generated": generated}
    if args.real:
        volumes["real"] = [
            read_real_volume(path, api, args, depth=len(generated[0]))
            for path in args.real
        ]
    labels = np.unique(
        np.concatenate([np.unique(v) for group in volumes.values() for v in group])
    )
    report = {"phases": {}}
    for phase in labels[labels != PORE_PHASE].tolist():
        balances = {
            source: tilt_balance(group, phase) for source, group in volumes.items()
        }
        report["phases"][phase] = balances
        print_phase(phase, balances)
    emit()
    path_field("Report", write_json(args.out / "report.json", report))


def generate_volumes(api, args):
    volumes = []
    status(f"Generating {args.samples} samples")
    for index in range(args.samples):
        volume = api.generate(seed=args.seed + index, **depth_options(args))
        volumes.append(volume.numpy())
        emit(paint(f"  sample {index + 1}/{args.samples} done", "dim"))
    return volumes


def read_real_volume(path, api, args, depth):
    """A real volume at the depths of the generated ones, `depth` LR voxels
    high, subsampled to the LR voxel. Its row 0 is the coating surface."""
    stride = round(api.pixels_per_voxel)
    top = max(0, round(depth_options(args)["depth_origin"]))
    volume = load_volume(path).numpy()[top : top + depth * stride]
    return volume[::stride, ::stride, ::stride]


def print_phase(phase, balances):
    section(f"Phase {phase}")
    emit(paint("  +/- = tilted fraction, balance = + minus -", "dim"))
    for name in SLOPE_AXES:
        for source, stats in balances.items():
            s = stats[name]
            emit(
                f"  d{name[0]}/d{name[1]} {source:9s} n={s['count']:4d}  "
                f"+{s['positive']:5.0%} -{s['negative']:5.0%}  "
                f"balance {s['balance']:+.2f}  mean {s['mean']:+.3f}±{s['sem']:.3f}"
            )


if __name__ == "__main__":
    main()
