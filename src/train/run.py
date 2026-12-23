"""Training a sample's two stages, NAME-lr then NAME-sr, or continuing one."""

import sys
from datetime import datetime

from src.config.build import change_setting
from src.config.io import PROJECT_ROOT, dump_yaml, resolve_path, shorten_path
from src.config.sample import build_stage_configs, load_sample
from src.config.schema import STAGES
from src.console import field, path_field, section, success
from src.data.images import load_images
from src.device import check_device
from src.export import check_lr_source, export_config, read_export
from src.train.checkpoint import (
    load_checkpoint,
    relocate,
    resolve_checkpoint,
    saved_config,
)
from src.train.loop import DONE, TrainingRun
from src.train.lr import LRTrainer
from src.train.sr import SRTrainer


def run(args):
    if args.resume is not None:
        resume(args)
        return
    configs = stage_configs(args)
    if args.show:
        show(configs, args.run_dir)
        return
    device = check_device(args.device)
    # Both stages are checked before LR starts, so a bad SR setting leaves no run.
    check_lr_source(configs["lr"], configs["sr"])
    name = args.run_dir
    if name is None:
        name = new_run_name(configs["lr"].nickname)
    dirs = stage_dirs(name)
    for stage, run_dir in dirs.items():
        if is_done(run_dir):
            section(f"{stage.upper()} training")
            path_field("Reuse finished", run_dir)
        else:
            train_stage(configs[stage], device, run_dir, lr_dir=dirs["lr"])
    success(f"Training finished: {dirs['lr']}, {dirs['sr']}")


def resume(args):
    stage, run_dir = resume_stage(
        args.resume,
        check_device(args.device),
        args.run_dir,
        steps=args.steps,
        path_map=args.path_map,
    )
    success(f"{stage.upper()} training finished: {run_dir}")
    if stage == "lr":
        path_field("Next", f"python train.py <sample> --run-dir {args.run_dir}  (SR)")


def stage_configs(args):
    """The configs of the sample with the command line's settings."""
    configs = build_stage_configs(load_sample(args.sample or "real"))
    for stage, path, value in (
        ("lr", "train.total_steps", args.steps),
        ("sr", "train.total_steps", args.sr_steps),
        ("sr", "lr_bank.size", args.bank_size),
    ):
        if value is not None:
            configs[stage] = change_setting(configs[stage], path, value)
    return configs


def show(configs, name):
    if name is not None:
        lr_run = str(stage_dir(name, "lr"))
        configs["sr"] = change_setting(configs["sr"], "source.lr_run", lr_run)
    for stage, config in configs.items():
        print(f"# {stage}\n{dump_yaml(config)}")


def new_run_name(nickname):
    """run/<YYYYMMDD-HHMM>-<nickname>, with _NN when that name is taken."""
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M")
    base = PROJECT_ROOT / "run" / (f"{stamp}-{nickname}" if nickname else stamp)
    name, sequence = base, 1
    while any(stage_dir(name, stage).exists() for stage in STAGES):
        sequence += 1
        name = base.with_name(f"{base.name}_{sequence:02d}")
    return name


def stage_dirs(name):
    """{stage: folder} of a run; an unfinished one stops with how to continue."""
    dirs = {stage: stage_dir(name, stage) for stage in STAGES}
    for path in dirs.values():
        if path.exists() and not is_done(path):
            try:
                resolve_checkpoint(path)
            except FileNotFoundError:
                sys.exit(f"{path} exists but saved no checkpoint; delete it: {path}")
            sys.exit(
                f"{path} exists but did not finish. Continue it with "
                f"python train.py --resume {path}/checkpoints --run-dir <new name>, "
                f"or delete it: {path}"
            )
    return dirs


def stage_dir(name, stage):
    return name.with_name(f"{name.name}-{stage}")


def is_done(run_dir):
    return (run_dir / DONE).is_file()


def train_stage(config, device, run_dir, lr_dir=None):
    """Train one new stage into run_dir; SR trains from the LR run lr_dir."""
    lr = None
    if config.stage == "sr":
        lr = read_export(lr_dir, "lr")
        check_lr_source(export_config(lr), config)
        config = change_setting(config, "source.lr_run", shorten_path(lr_dir))
        config = change_setting(config, "source.lr_step", lr["step"])
    training = TrainingRun(build_trainer(config, device, lr), run_dir)
    describe(config, run_dir)
    return training.train()


def resume_stage(resume, device, name, steps=None, path_map=None):
    """Continue one stage from a checkpoint into the new NAME-<stage>."""
    payload = relocate(load_checkpoint(resolve_checkpoint(resume)), path_map)
    run_dir = stage_dirs(name)[payload["stage"]]
    if run_dir.exists():
        raise FileExistsError(f"run directory already exists: {run_dir}")
    config = saved_config(payload)
    if steps is not None:
        config = change_setting(config, "train.total_steps", steps)
    if config.train.total_steps <= payload["step"]:
        raise ValueError(f"--steps must exceed the {payload['step']} completed steps.")
    saved = {}
    if config.stage == "sr":
        saved = {"lr": payload["lr"], "bank_state": payload["bank"]}
    trainer = build_trainer(config, device, **saved)
    training = TrainingRun(trainer, run_dir, payload)
    describe(config, run_dir)
    path_field("Resume", resume)
    return config.stage, training.train()


def build_trainer(config, device, lr=None, bank_state=None):
    """The stage's trainer. SR takes its LR export, and on a resume its bank."""
    planes = training_images(config)
    if config.stage == "lr":
        return LRTrainer(config, device, planes)
    return SRTrainer(config, device, planes, lr, bank_state)


def training_images(config):
    folders = {
        plane: [resolve_path(path) for path in paths]
        for plane, paths in config.data.images.items()
    }
    return load_images(folders, config.data.num_phases)


def describe(config, run_dir):
    section(f"{config.stage.upper()} training")
    data = config.data
    field(
        "Resolution",
        f"crops {data.sr_size} px -> LR {data.lr_size} voxels, SR x{data.scale}",
    )
    if config.stage == "sr":
        source = config.source
        field("LR source", f"{source.lr_run} (step {source.lr_step})")
    path_field("Run", run_dir)
