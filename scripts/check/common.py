import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from src.axes import PLANES
from src.config.io import PROJECT_ROOT, load_generation_settings
from src.console import path_field
from src.device import default_device
from src.export import VERSION, read_export, resolve_export
from src.storage import save_volume

DIFF_CMAP = ListedColormap(("#f7f7f7", "#e63946"))


# Flags -------------------------------------------------------------------


def non_negative_float(value):
    parsed = float(value)
    if not 0.0 <= parsed < float("inf"):
        raise argparse.ArgumentTypeError("value must be finite and non-negative")
    return parsed


def positive_float(value):
    parsed = float(value)
    if not 0.0 < parsed < float("inf"):
        raise argparse.ArgumentTypeError("value must be finite and positive")
    return parsed


def positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def non_negative_int(value):
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def add_device_argument(parser):
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "mps"),
        default=default_device(),
        help="Compute device; CUDA, then Apple MPS, then CPU when available.",
    )


def add_seed_argument(parser):
    parser.add_argument(
        "--seed", type=int, default=0, help="Reproducible seed (default: 0)."
    )


def add_out_argument(parser):
    parser.add_argument(
        "--out",
        type=Path,
        help="Results folder (default: a new folder under checks/).",
    )


def add_view_arguments(parser):
    parser.add_argument(
        "--view", action="store_true", help="Show the result in a slice viewer."
    )
    parser.add_argument(
        "--napari", action="store_true", help="Show the 3D phase volume in Napari."
    )


def add_run_argument(parser, stage):
    parser.add_argument(
        "--run",
        type=Path,
        help=f"Training run: run/NAME, NAME, NAME-lr or NAME-sr; its {stage.upper()} "
        "export is used (default: the newest run in run/).",
    )


def add_guidance_argument(parser, what="anchors and target fractions"):
    parser.add_argument(
        "--guidance",
        type=non_negative_float,
        help=f"DPS strength toward {what}; 0 turns it off (default: config/generation.yaml).",
    )


def add_depth_arguments(parser):
    parser.add_argument(
        "--depth-origin",
        type=float,
        help="Source pixels from the coating surface to the volume's top row "
        "(default: 0).",
    )
    parser.add_argument(
        "--depth-extent",
        type=positive_float,
        help="Coating thickness in source pixels (default: the training side image "
        "height; required when those heights differ).",
    )


def depth_options(args):
    """The depth keywords of LowResolutionAPI.generate and SR refine."""
    origin = 0.0 if args.depth_origin is None else args.depth_origin
    return {"depth_origin": origin, "depth_extent": args.depth_extent}


def add_generation_arguments(parser, *, guidance=True):
    """Flags shared by the LR checks."""
    add_run_argument(parser, "lr")
    add_seed_argument(parser)
    if guidance:
        add_guidance_argument(parser)
    add_depth_arguments(parser)
    add_out_argument(parser)
    add_view_arguments(parser)
    add_device_argument(parser)


def find_export(run, stage):
    """generator.pt of a run's stage: run is a run folder or its name (NAME,
    NAME-lr, NAME-sr, also under run/), or None for the newest such export."""
    if run is None:
        return newest_export(stage)
    path = Path(run).expanduser()
    if not path.exists() and not path.is_absolute():
        path = PROJECT_ROOT / "run" / path
    if path.is_file():
        return resolve_export(path).resolve()
    name = path.name
    for suffix in ("-lr", "-sr"):
        name = name.removesuffix(suffix)
    folder = path.with_name(f"{name}-{stage}")
    try:
        read_export(folder, stage)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(
            f"no {stage.upper()} export for --run {run}: {error}"
        ) from None
    return resolve_export(folder).resolve()


def newest_export(stage):
    paths = (PROJECT_ROOT / "run").glob(f"*-{stage}/generator.pt")
    for path in sorted(paths, key=lambda path: path.stat().st_mtime, reverse=True):
        try:
            read_export(path, stage)
        except ValueError:
            continue
        return path.resolve()
    raise SystemExit(f"no v{VERSION} {stage.upper()} export found in run/; give --run.")


# Results -----------------------------------------------------------------


def prepare_output(args, script):
    if not getattr(args, "view", False):
        plt.switch_backend("Agg")
    if args.out is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        args.out = PROJECT_ROOT / "checks" / f"{stamp}_{Path(script).stem}"
    args.out = args.out.expanduser().resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    path_field("Results", args.out)
    return args.out


def prepare_check(args, script, stage="lr"):
    """The results folder, the export (args.weight) and config/generation.yaml, with
    unset --guidance taken from it."""
    prepare_output(args, script)
    args.weight = find_export(args.run, stage)
    path_field("Weights", args.weight)
    settings = load_generation_settings()
    if getattr(args, "guidance", False) is None:
        args.guidance = settings.guidance
    return settings


def write_json(path, data):
    with path.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")
    return path


def save_results(volume, args, num_phases):
    path = args.out / "volume.tiff"
    save_volume(volume, path)
    path_field("Volume", path)
    fig = slice_figure(volume, num_phases)
    fig.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(fig)
    metadata = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    metadata["shape"] = list(volume.shape)
    write_json(path.with_suffix(".json"), metadata)
    path_field("Preview", path.with_suffix(".png"))


def format_phases(values):
    return "  ".join(
        f"phase {phase}: {float(value):.2%}" for phase, value in enumerate(values)
    )


# Figures -----------------------------------------------------------------


def middle_slices(volume):
    """Center xy, xz and yz sections."""
    middle = tuple(size // 2 for size in volume.shape)
    return volume[middle[0]], volume[:, middle[1]], volume[:, :, middle[2]]


def show_labels(panel, image, num_phases, title):
    panel.imshow(
        image.numpy(),
        cmap="gray",
        vmin=-0.5,
        vmax=num_phases - 0.5,
        interpolation="nearest",
    )
    panel.set_title(title)
    panel.axis("off")


def show_difference(panel, mask, title, **options):
    panel.imshow(
        mask.numpy(), cmap=DIFF_CMAP, vmin=0, vmax=1, interpolation="nearest", **options
    )
    panel.set_title(title)
    panel.axis("off")


def slice_figure(volume, num_phases):
    fig, panels = plt.subplots(1, 3, figsize=(10, 4))
    for panel, plane, image in zip(panels, PLANES, middle_slices(volume), strict=True):
        show_labels(panel, image, num_phases, plane)
    fig.tight_layout()
    return fig


def show_slices(volume, num_phases, title):
    fig = slice_figure(volume, num_phases)
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def show_napari(volume, name="Generated output"):
    import napari

    viewer = napari.Viewer()
    viewer.add_labels(volume.numpy(), name=name)
    viewer.dims.ndisplay = 3
    napari.run()


def show(volume, args, num_phases, title):
    """The viewer the flags ask for; none by default."""
    if args.napari:
        show_napari(volume)
    elif args.view:
        show_slices(volume, num_phases, title)
