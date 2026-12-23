import os
import re
from collections.abc import Mapping
from pathlib import Path, PurePosixPath, PureWindowsPath

import torch

from src.config.build import build_config
from src.config.schema import is_section
from src.export import STAGE_NAMES
from src.storage import torch_save

FORMAT = "diffusion-gan3d.train"
VERSION = 6


def save_checkpoint(payload, root, export_payload):
    folder = root / "checkpoints"
    path = folder / f"step_{payload['step']:08d}.pt"
    export = folder / f"generator_{payload['step']:08d}.pt"
    for target in (path, export, path.with_suffix(".complete")):
        if target.exists():
            raise FileExistsError(target)
    torch_save(payload, path, overwrite=False)
    torch_save(export_payload, export, overwrite=False)
    complete_checkpoint(path)


def remove_checkpoint(root, step):
    path = root / "checkpoints" / f"step_{step:08d}.pt"
    # The marker first, so a half-removed checkpoint never counts as complete.
    path.with_suffix(".complete").unlink(missing_ok=True)
    path.unlink(missing_ok=True)
    path.with_name(f"generator_{step:08d}.pt").unlink(missing_ok=True)


def complete_checkpoint(path):
    """Publish completion only after the checkpoint has been flushed and closed."""
    with path.with_suffix(".complete").open("x", encoding="ascii") as file:
        file.write(f"{path.stat().st_size}\n")
        file.flush()
        os.fsync(file.fileno())


def resolve_checkpoint(value):
    """The latest completed step of a run folder, or a completed step file."""
    path = Path(value).expanduser().resolve()
    if path.is_dir():
        root = path / "checkpoints" if (path / "checkpoints").is_dir() else path
        candidates = []
        for candidate in root.glob("step_*.pt"):
            match = re.fullmatch(r"step_(\d+)\.pt", candidate.name)
            if match:
                candidates.append((int(match[1]), candidate))
        for _, candidate in sorted(candidates, reverse=True):
            if is_complete(candidate):
                return candidate
        raise FileNotFoundError(f"no completed training checkpoint found: {value}")
    if not path.is_file():
        raise FileNotFoundError(f"no completed training checkpoint found: {value}")
    if not is_complete(path):
        raise ValueError(f"training checkpoint is incomplete: {path}")
    return path


def is_complete(path):
    try:
        return path.with_suffix(".complete").read_text(encoding="ascii") == (
            f"{path.stat().st_size}\n"
        )
    except (FileNotFoundError, UnicodeError):
        return False


def load_checkpoint(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(payload, Mapping)
        or payload.get("format") != FORMAT
        or payload.get("version") != VERSION
        or payload.get("stage") not in STAGE_NAMES
    ):
        raise ValueError(f"not a v{VERSION} training checkpoint: {path}.")
    return dict(payload)


def relocate(payload, path_map):
    """Replace saved path prefixes (image folders, source.lr_run) OLD by NEW."""
    if not path_map:
        return payload
    pairs, seen = [], set()
    for old, new in path_map:
        if not str(old).strip() or not str(new).strip():
            raise ValueError("--path-map needs non-empty OLD and NEW prefixes.")
        old = _pure_path(old)
        if old in seen or ".." in old.parts:
            raise ValueError("--path-map OLD prefixes must be distinct and normalized.")
        seen.add(old)
        pairs.append((old, PurePosixPath(Path(new).expanduser().as_posix())))
    # Longest prefix first, so a nested OLD wins over its parent.
    pairs.sort(key=lambda pair: len(pair[0].parts), reverse=True)
    matched = set()
    config = dict(payload["config"])
    data = dict(config["data"])
    data["images"] = {
        plane: [_remap(folder, pairs, matched) for folder in folders]
        for plane, folders in data["images"].items()
    }
    config["data"] = data
    if config.get("source", {}).get("lr_run") is not None:
        config["source"] = dict(config["source"])
        config["source"]["lr_run"] = _remap(config["source"]["lr_run"], pairs, matched)
    for old, _ in pairs:
        if old not in matched:
            example = next(iter(data["images"].values()), [None])[0]
            hint = f"; saved paths look like {example}" if example else ""
            raise ValueError(f"--path-map OLD matches no saved path: {old}{hint}")
    result = dict(payload)
    result["config"] = config
    result["path_maps"] = [
        *payload["path_maps"],
        [[old.as_posix(), new.as_posix()] for old, new in pairs],
    ]
    return result


def _remap(value, pairs, matched):
    for old, new in pairs:
        try:
            relative = _pure_path(value).relative_to(old)
        except ValueError:
            continue
        matched.add(old)
        return new.joinpath(*relative.parts).as_posix()
    return value


def _pure_path(value):
    text = str(value).replace("\\", "/")
    return PureWindowsPath(text) if PureWindowsPath(text).drive else PurePosixPath(text)


def saved_config(payload):
    """The checkpoint config under the current schema; no key is filled in."""
    values = payload["config"]
    try:
        config = build_config(values)
    except ValueError as error:
        raise ValueError(f"checkpoint config does not match this version: {error}")
    missing = _missing_keys(type(config), values)
    if missing:
        raise ValueError(
            "checkpoint config does not match this version: missing "
            + ", ".join(missing)
        )
    return config


def _missing_keys(cls, values, path=""):
    missing = []
    for name, setting in cls.model_fields.items():
        key = f"{path}{name}"
        if name not in values:
            missing.append(key)
        elif is_section(setting) and isinstance(values[name], Mapping):
            missing.extend(_missing_keys(setting.annotation, values[name], f"{key}."))
    return missing
