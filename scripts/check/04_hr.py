import argparse
import gc
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.check.common import (
    add_depth_arguments,
    add_device_argument,
    add_guidance_argument,
    add_out_argument,
    add_run_argument,
    add_seed_argument,
    add_view_arguments,
    depth_options,
    find_export,
    format_phases,
    non_negative_int,
    positive_int,
    prepare_output,
    write_json,
)
from src.api import SuperResolutionAPI, lr_fractions
from src.axes import PLANES
from src.console import field, metric, path_field, section, status
from src.data.resize import downsample
from src.device import empty_cache
from src.stats.labels import phase_fractions
from src.storage import load_probabilities, load_volume, save_probabilities, save_volume


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Refine an LR volume with SR; the SR export carries its LR model."
    )
    add_run_argument(parser, "sr")
    parser.add_argument(
        "--input",
        type=Path,
        help="Existing LR label TIFF or fractional .pt (default: generate one "
        "with the LR model the SR export carries).",
    )
    add_out_argument(parser)
    add_device_argument(parser)
    add_seed_argument(parser)
    add_guidance_argument(parser, "LR anchors and target fractions")
    add_depth_arguments(parser)
    parser.add_argument(
        "--tile-size",
        type=positive_int,
        help="HR tile edge (default: SR training size).",
    )
    parser.add_argument(
        "--overlap",
        type=non_negative_int,
        help="HR overlap (default: scale-aligned, at most 8).",
    )
    add_view_arguments(parser)
    check_refinement(parser.parse_args(argv))


def check_refinement(args):
    section("SR generation check")
    root = prepare_output(args, __file__)
    weight = find_export(args.run, "sr")
    path_field("SR weights", weight)
    sr = SuperResolutionAPI(weight, args.device)
    low = read_low_resolution(sr, args)
    tile_size, default_overlap = sr.default_tiling(args.tile_size)
    overlap = default_overlap if args.overlap is None else args.overlap
    status(f"Refining LR {tuple(low.shape[-3:])}")
    high = sr.refine(
        low,
        seed=args.seed,
        tile_size=tile_size,
        overlap=overlap,
        **depth_options(args),
    )
    fractional = low.ndim == 4
    low_labels = low.argmax(0) if fractional else low
    save_volume(low_labels, root / "lr.tiff")
    save_volume(high, root / "hr.tiff")
    if fractional:
        save_probabilities(low, root / "lr_probs.pt")
    low_probs = lr_fractions(low, sr.num_phases)[None]
    # This compares categorical output occupancy, not an unknown HR ground truth.
    # One phase at a time avoids a full-size HR one-hot volume.
    coarse_error = sum(
        (downsample((high == p)[None, None].float(), low.shape[-3:]) - low_probs[:, p])
        .abs()
        .sum()
        .item()
        for p in range(sr.num_phases)
    )
    report = {
        "sr_weights": str(weight),
        "input": str(args.input.resolve()) if args.input else None,
        "seed": args.seed,
        "sr_size": sr.sr_size,
        "lr_size": sr.lr_size,
        "scale": sr.scale,
        "lr_shape": list(low.shape[-3:]),
        "hr_shape": list(high.shape),
        "tile_size": tile_size,
        "overlap": overlap,
        "margin": sr.margin,
        "lr_guidance": args.guidance,
        "lr_phase_fractions": low_probs.mean((0, 2, 3, 4)).tolist(),
        "hr_label_phase_fractions": phase_fractions(high, sr.num_phases).tolist(),
        "hr_label_coarse_mae": coarse_error / low_probs.numel(),
        "has_measured_3d_reference": False,
    }
    write_json(root / "report.json", report)
    field("HR shape", tuple(high.shape))
    section("Quality")
    metric("LR phase VF", format_phases(report["lr_phase_fractions"]))
    metric("HR phase VF", format_phases(report["hr_label_phase_fractions"]))
    metric("Coarse MAE", f"{report['hr_label_coarse_mae']:.4f}")
    path_field("Comparison", root / "comparison.png")
    comparison(
        low_labels.cpu(),
        high.cpu(),
        sr.num_phases,
        root / "comparison.png",
        show=args.view and not args.napari,
    )
    if args.napari:
        import napari

        viewer = napari.Viewer()
        scale = sr.scale
        viewer.add_labels(
            low_labels.cpu().numpy(),
            name="LR",
            scale=(scale,) * 3,
            translate=((scale - 1) / 2,) * 3,
        )
        viewer.add_labels(high.cpu().numpy(), name="Generated HR")
        viewer.dims.ndisplay = 3
        napari.run()


def read_low_resolution(sr, args):
    if args.input:
        reader = (
            load_probabilities if args.input.suffix.lower() == ".pt" else load_volume
        )
        return reader(args.input)
    if args.guidance is None:
        args.guidance = sr.lr.settings.guidance
    status("Generating LR")
    low = sr.lr.generate_probs(
        seed=args.seed, guidance=args.guidance, **depth_options(args)
    )
    gc.collect()
    empty_cache(sr.device)
    return low


def comparison(low, high, phases, path, show):
    fig, panels = plt.subplots(3, 3, figsize=(10, 10))
    for row, (title, volume) in enumerate(
        (("LR", low), ("Nearest baseline", high), ("Generated HR", high))
    ):
        for axis, plane in enumerate(PLANES):
            index = volume.shape[axis] // 2
            if row == 1:
                # The three displayed planes match 3D nearest interpolation
                # without allocating a second complete HR volume.
                source_index = index * low.shape[axis] // high.shape[axis]
                image = low.select(axis, source_index)
                size = tuple(n for a, n in enumerate(high.shape) if a != axis)
                image = F.interpolate(
                    image[None, None].float(), size=size, mode="nearest"
                )[0, 0]
            else:
                image = volume.select(axis, index)
            panels[row, axis].imshow(
                image.numpy(),
                cmap="gray",
                vmin=0,
                vmax=max(1, phases - 1),
                interpolation="nearest",
            )
            panels[row, axis].set_title(f"{title} / {plane} / index {index}")
            panels[row, axis].axis("off")
    fig.suptitle("Same field of view — generated HR has no measured 3D reference")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    if show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
