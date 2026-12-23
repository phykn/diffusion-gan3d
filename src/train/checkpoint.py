"""Training checkpoints: the state of a step with the export of its EMA, how a
resume finds them, and moving their saved paths."""

import os
from collections.abc import Mapping
from pathlib import Path, PurePosixPath, PureWindowsPath

import torch

from src.config.build import build_config, to_dict
from src.config.schema import STAGES
from src.storage import torch_save

FORMAT = "diffusion-gan3d.train"
VERSION = 6


def save_checkpoint(payload, export, root):
    state_path, export_path = _step_files(root, payload["step"])
    torch_save(payload, state_path, overwrite=False)
    torch_save(export, export_path, overwrite=False)
    complete_checkpoint(state_path)


def complete_checkpoint(path):
    """Mark a checkpoint as complete, once its files are flushed and closed."""
    with path.with_suffix(".complete").open("x", encoding="ascii") as file:
        file.write(_marker_text(path))
        file.flush()
        os.fsync(file.fileno())


def remove_checkpoint(root, step):
    state_path, export_path = _step_files(root, step)
    # The marker first, so a half-removed checkpoint never counts as complete.
    for path in (state_path.with_suffix(".complete"), state_path, export_path):
        path.unlink(missing_ok=True)


def resolve_checkpoint(value):
    """The latest completed step of a run folder, or a completed step file."""
    path = Path(value).expanduser().resolve()
    if path.is_file():
        if not _is_complete(path):
            raise ValueError(f"training checkpoint is incomplete: {path}")
        return path
    folder = path / "checkpoints" if (path / "checkpoints").is_dir() else path
    # Zero-padded names sort by step.
    for checkpoint in sorted(folder.glob("step_*.pt"), reverse=True):
        if _is_complete(checkpoint):
            return checkpoint
    raise FileNotFoundError(f"no completed training checkpoint found: {value}")


def load_checkpoint(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(payload, Mapping)
        or payload.get("format") != FORMAT
        or payload.get("version") != VERSION
        or payload.get("stage") not in STAGES
    ):
        raise ValueError(f"not a v{VERSION} training checkpoint: {path}.")
    return dict(payload)


def saved_config(payload):
    """The checkpoint config under the current schema; no key is filled in."""
    values = payload["config"]
    problem = "checkpoint config does not match this version: "
    try:
        config = build_config(values)
    except ValueError as error:
        raise ValueError(f"{problem}{error}") from None
    missing = _missing_keys(to_dict(config), values)
    if missing:
        raise ValueError(f"{problem}missing {', '.join(missing)}")
    return config


def relocate(payload, path_map):
    """The payload with saved path prefixes (image folders, source.lr_run)
    replaced by path_map, a list of (OLD, NEW)."""
    if not path_map:
        return payload
    prefixes = _parse_path_map(path_map)
    used = set()

    def move(value):
        path = _pure_path(value)
        for old, new in prefixes:
            if path.is_relative_to(old):
                used.add(old)
                return new.joinpath(*path.relative_to(old).parts).as_posix()
        return value

    config = dict(payload["config"])
    images = {
        plane: [move(folder) for folder in folders]
        for plane, folders in config["data"]["images"].items()
    }
    config["data"] = {**config["data"], "images": images}
    source = config.get("source")
    if source is not None and source["lr_run"] is not None:
        config["source"] = {**source, "lr_run": move(source["lr_run"])}
    for old, _ in prefixes:
        if old not in used:
            example = next(iter(images.values()))[0]
            raise ValueError(
                f"--path-map OLD matches no saved path: {old}; "
                f"saved paths look like {example}"
            )
    path_map = [[old.as_posix(), new.as_posix()] for old, new in prefixes]
    return {
        **payload,
        "config": config,
        "path_maps": [*payload["path_maps"], path_map],
    }


def _step_files(root, step):
    folder = root / "checkpoints"
    return folder / f"step_{step:08d}.pt", folder / f"generator_{step:08d}.pt"


def _marker_text(path):
    return f"{path.stat().st_size}\n"


def _is_complete(path):
    marker = path.with_suffix(".complete")
    try:
        return marker.read_text(encoding="ascii") == _marker_text(path)
    except (FileNotFoundError, UnicodeError):
        return False


def _missing_keys(expected, values, prefix=""):
    missing = []
    for key, value in expected.items():
        if key not in values:
            missing.append(f"{prefix}{key}")
        elif isinstance(value, dict):
            missing += _missing_keys(value, values[key], f"{prefix}{key}.")
    return missing


def _parse_path_map(path_map):
    prefixes = {}
    for old, new in path_map:
        if not str(old).strip() or not str(new).strip():
            raise ValueError("--path-map needs non-empty OLD and NEW prefixes.")
        old = _pure_path(old)
        if old in prefixes or ".." in old.parts:
            raise ValueError("--path-map OLD prefixes must be distinct and normalized.")
        prefixes[old] = PurePosixPath(Path(new).expanduser().as_posix())
    # Longest first, so a nested OLD wins over its parent.
    return sorted(
        prefixes.items(), key=lambda prefix: len(prefix[0].parts), reverse=True
    )


def _pure_path(value):
    """A saved path of either system, comparable with others."""
    text = str(value).replace("\\", "/")
    windows = PureWindowsPath(text)
    return windows if windows.drive else PurePosixPath(text)
