"""Exported generators: the EMA weights with their settings. An SR export
carries the LR export it refines."""

from collections.abc import Mapping
from pathlib import Path

import torch

from src.config.build import build_config, to_dict
from src.config.schema import BETA_MAX, BETA_MIN, EMBEDDING_CHANNELS, LATENT_CHANNELS
from src.data.depth import DEPTH_CHANNELS
from src.model.denoiser import Denoiser3D
from src.model.diffusion import Diffusion

FORMAT = "diffusion-gan3d.export"
VERSION = 5


def export_payload(config, step, model, lr=None):
    """What an export file holds; model is the state dict of the weights."""
    if (config.stage == "sr") != (lr is not None):
        raise ValueError("an SR export carries its LR export; an LR export does not.")
    payload = {
        "format": FORMAT,
        "version": VERSION,
        "stage": config.stage,
        "step": int(step),
        "config": to_dict(config),
        "model": {
            name: value.detach().to("cpu", torch.float32, copy=True)
            for name, value in model.items()
        },
    }
    if lr is not None:
        payload["lr"] = check_export(lr, "lr")
    return payload


def read_export(weights, stage):
    """Load and check an export: a run folder, a generator.pt or a payload."""
    if isinstance(weights, Mapping):
        return check_export(weights, stage)
    path = resolve_export(weights)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return check_export(payload, stage, path)


def resolve_export(weights):
    path = Path(weights).expanduser()
    if path.is_dir():
        path = path / "generator.pt"
    if not path.is_file():
        raise FileNotFoundError(f"export not found: {path}")
    return path


def check_export(payload, stage, path=None):
    if (
        not isinstance(payload, Mapping)
        or payload.get("format") != FORMAT
        or payload.get("version") != VERSION
        or payload.get("stage") != stage
    ):
        where = "" if path is None else f": {path}"
        raise ValueError(f"not a v{VERSION} {stage.upper()} export{where}.")
    if stage == "sr":
        check_export(payload.get("lr"), "lr", path)
    return dict(payload)


def export_config(payload):
    return build_config(payload["config"])


def check_lr_source(lr, sr):
    """Raise if the SR settings differ from the LR ones the SR model depends on."""
    differences = []
    for name in ("sr_size", "lr_size", "num_phases", "depth_extent"):
        theirs, mine = getattr(lr.data, name), getattr(sr.data, name)
        if theirs != mine:
            differences.append(f"data.{name} {theirs} (LR) != {mine} (SR)")
    if differences:
        raise ValueError(
            "the LR model does not fit these SR settings: " + "; ".join(differences)
        )


def load_denoiser(payload, config):
    model = build_denoiser(config)
    model.load_state_dict(payload["model"], strict=True)
    return model.eval().requires_grad_(False)


def build_denoiser(config):
    return Denoiser3D(
        num_phases=config.data.num_phases,
        channels=config.model.generator.channels,
        embedding_channels=EMBEDDING_CHANNELS,
        latent_channels=LATENT_CHANNELS,
        depth_channels=DEPTH_CHANNELS,
        gradient_checkpointing=config.model.gradient_checkpointing,
        coarse_enabled=config.stage == "sr",
    )


def build_diffusion(config):
    return Diffusion(config.model.diffusion.num_steps, BETA_MIN, BETA_MAX)
