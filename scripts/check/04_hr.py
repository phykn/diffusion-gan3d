import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.check.common import (
    add_run_arguments,
    add_view_argument,
    depth_options,
    format_phases,
    load_api,
    write_json,
)
from scripts.check.figures import black_to_white, show_labels, view_volumes
from src.api import lr_fractions
from src.axes import PLANES
from src.console import field, metric, path_field, section, status
from src.data.resize import downsample_labels
from src.device import empty_cache
from src.stats.labels import phase_fractions
from src.storage import load_probabilities, load_volume, save_probabilities, save_volume


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Refine an LR volume with SR; the SR export carries its LR model."
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Existing LR label TIFF or fractional .pt (default: generate one "
        "with the LR model the SR export carries).",
    )
    add_run_arguments(parser, "sr")
    add_view_argument(parser)
    check_refinement(parser.parse_args(argv))


def check_refinement(args):
    section("SR generation check")
    sr = load_api(args, __file__, "sr")
    low = read_low_resolution(sr, args)
    tile_size, overlap = sr.default_tiling()
    status(f"Refining LR {tuple(low.shape[-3:])}")
    high = sr.refine(
        low,
        seed=args.seed,
        tile_size=tile_size,
        overlap=overlap,
        **depth_options(args),
    )
    fractions = lr_fractions(low, sr.num_phases)
    labels = low
    if low.ndim == 4:
        labels = low.argmax(0)
        save_probabilities(low, args.out / "lr_probs.pt")
    save_volume(labels, args.out / "lr.tiff")
    save_volume(high, args.out / "hr.tiff")
    # How well the HR labels keep the LR input; there is no HR ground truth.
    coarse = downsample_labels(high, sr.num_phases, fractions.shape[1:])
    coarse_error = sum(
        float((mine - given).abs().sum())
        for mine, given in zip(coarse, fractions, strict=True)
    )
    report = {
        "sr_weights": str(args.weight),
        "input": str(args.input.resolve()) if args.input else None,
        "seed": args.seed,
        "sr_size": sr.sr_size,
        "lr_size": sr.lr_size,
        "scale": sr.scale,
        "lr_shape": labels.shape,
        "hr_shape": high.shape,
        "tile_size": tile_size,
        "overlap": overlap,
        "margin": sr.margin,
        "lr_phase_fractions": fractions.mean((1, 2, 3)).tolist(),
        "hr_label_phase_fractions": phase_fractions(high, sr.num_phases).tolist(),
        "hr_label_coarse_mae": coarse_error / fractions.numel(),
    }
    write_json(args.out / "report.json", report)
    field("HR shape", tuple(high.shape))
    section("Quality")
    metric("LR phase VF", format_phases(report["lr_phase_fractions"]))
    metric("HR phase VF", format_phases(report["hr_label_phase_fractions"]))
    metric("Coarse MAE", f"{report['hr_label_coarse_mae']:.4f}")
    comparison = args.out / "comparison.png"
    path_field("Comparison", comparison)
    save_comparison(labels, high, sr.num_phases, comparison)
    if args.view:
        view_volumes(lr=labels, hr=high)


def read_low_resolution(sr, args):
    if args.input is None:
        status("Generating LR")
        low = sr.lr.generate_probs(seed=args.seed, **depth_options(args))
        # On MPS the memory check of SR counts what LR left cached as used.
        empty_cache(sr.device)
        return low
    if args.input.suffix.lower() == ".pt":
        return load_probabilities(args.input)
    return load_volume(args.input)


def save_comparison(low, high, num_phases, path):
    """The middle sections of LR, its nearest upsampling and the generated HR."""
    fig, panels = plt.subplots(3, 3, figsize=(10, 10))
    for axis, plane in enumerate(PLANES):
        low_size, high_size = low.shape[axis], high.shape[axis]
        middle = high_size // 2
        generated = high.select(axis, middle)
        source = low.select(axis, middle * low_size // high_size)
        nearest = F.interpolate(source[None, None].float(), size=generated.shape)[0, 0]
        for panel, title, image, index in (
            (panels[0, axis], "LR", low.select(axis, low_size // 2), low_size // 2),
            (panels[1, axis], "Nearest baseline", nearest, middle),
            (panels[2, axis], "Generated HR", generated, middle),
        ):
            title = f"{title} / {plane} / index {index}"
            show_labels(panel, image, num_phases, title, black_to_white(num_phases))
    fig.suptitle("Same field of view — generated HR has no measured 3D reference")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
