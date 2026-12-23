"""What the check scripts share: flags, a run's export, and saved results."""

import json
from datetime import datetime
from pathlib import Path

from scripts.check.figures import save_preview
from src.api import LowResolutionAPI, SuperResolutionAPI
from src.cli import add_device_argument, non_negative_float, positive_float
from src.config.io import PROJECT_ROOT, load_generation_settings
from src.console import path_field
from src.export import VERSION, read_export, resolve_export
from src.storage import save_volume

# Flags -------------------------------------------------------------------


def add_run_arguments(parser, stage):
    """The flags of every check that generates volumes with a run's model."""
    parser.add_argument(
        "--run",
        type=Path,
        help=f"Training run: run/NAME, NAME, NAME-lr or NAME-sr; its {stage.upper()} "
        "export is used (default: the newest run in run/).",
    )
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
    add_seed_argument(parser)
    add_out_argument(parser)
    add_device_argument(parser)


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


def add_guidance_argument(parser):
    parser.add_argument(
        "--guidance",
        type=non_negative_float,
        default=load_generation_settings().guidance,
        help="DPS strength toward anchors and target fractions; 0 turns it off "
        "(default: config/generation.yaml).",
    )


def add_view_argument(parser):
    parser.add_argument(
        "--view", action="store_true", help="Open the result in the Napari 3D viewer."
    )


def depth_options(args):
    """The depth keywords of LowResolutionAPI.generate and SR refine."""
    origin = 0.0 if args.depth_origin is None else args.depth_origin
    return {"depth_origin": origin, "depth_extent": args.depth_extent}


# Runs --------------------------------------------------------------------


def load_api(args, script, stage):
    """Make the results folder, then load --run's export, stored as args.weight."""
    make_results_folder(args, script)
    args.weight = find_export(args.run, stage)
    if stage == "lr":
        path_field("Weights", args.weight)
        return LowResolutionAPI(args.weight, args.device)
    path_field("SR weights", args.weight)
    return SuperResolutionAPI(args.weight, args.device)


def find_export(run, stage):
    """generator.pt of a run's stage: run is a run folder or its name (NAME,
    NAME-lr, NAME-sr, also under run/), or None for the newest such export."""
    if run is None:
        return newest_export(stage)
    path = Path(run).expanduser()
    if not path.exists() and not path.is_absolute():
        path = PROJECT_ROOT / "run" / path
    if path.is_file():
        return path.resolve()
    name = path.name.removesuffix("-lr").removesuffix("-sr")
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


def make_results_folder(args, script):
    if args.out is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        args.out = PROJECT_ROOT / "checks" / f"{stamp}_{Path(script).stem}"
    args.out = args.out.expanduser().resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    path_field("Results", args.out)


def save_results(volume, args, num_phases):
    """volume.tiff, its middle sections and the settings that made it."""
    path = args.out / "volume.tiff"
    save_volume(volume, path)
    path_field("Volume", path)
    preview = path.with_suffix(".png")
    save_preview(volume, num_phases, preview)
    metadata = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    metadata["shape"] = list(volume.shape)
    write_json(path.with_suffix(".json"), metadata)
    path_field("Preview", preview)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def format_phases(values):
    return "  ".join(
        f"phase {phase}: {float(value):.2%}" for phase, value in enumerate(values)
    )
