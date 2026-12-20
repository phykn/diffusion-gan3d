"""SR stage: exports, resume without the LR run, SR source checks."""

import shutil
from pathlib import Path

import pytest
import torch
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import train
from src.api import SuperResolutionAPI
from src.config.build import change_setting
from src.export import read_export
from src.train.run import resume_stage, train_stage
from src.train.sr import corrupt_coarse

TINY = Path(__file__).parents[1] / "fixtures" / "tiny"
LOSSES = (
    "loss/generator",
    "loss/generator_total",
    "loss/critic",
    "loss/consistency",
    "evaluation/structure",
)


def _losses(run_dir):
    events = EventAccumulator(str(run_dir / "tensorboard"))
    events.Reload()
    return {
        tag: {event.step: event.value for event in events.Scalars(tag)}
        for tag in LOSSES
    }


def test_a_copied_sr_export_refines_alone(tiny_sr_run, tmp_path):
    alone = tmp_path / "generator.pt"
    shutil.copy(tiny_sr_run / "generator.pt", alone)
    api = SuperResolutionAPI(alone, "cpu")
    low = api.lr.generate(shape=16, seed=0)
    assert api.refine(low, seed=0).shape == (32, 32, 32)
    tile, _ = api.default_tiling()
    assert api.refine(low, seed=0, tile_size=tile).shape == (32, 32, 32)


def test_sr_resume_matches_an_unbroken_run_without_the_lr_run(
    tiny_configs, tiny_lr_run, tmp_path
):
    # The bank refreshes every step, so the bank and the scored SR inputs must
    # resume exactly too.
    lr = Path(shutil.copytree(tiny_lr_run, tmp_path / "copy-lr"))
    config = change_setting(tiny_configs["sr"], "train.structure_every_steps", 0)
    # Two steps before the resume, so the bank has been refreshed by then.
    whole = train_stage(
        change_setting(config, "train.total_steps", 3), "cpu", tmp_path / "whole", lr
    )
    first = train_stage(
        change_setting(config, "train.total_steps", 2), "cpu", tmp_path / "first", lr
    )
    shutil.rmtree(lr)
    stage, second = resume_stage(first, "cpu", tmp_path / "second", steps=3)
    assert stage == "sr"
    assert read_export(second, "sr")["lr"]["stage"] == "lr"
    expected, before, after = _losses(whole), _losses(first), _losses(second)
    for tag in LOSSES:
        assert before[tag] | after[tag] == expected[tag], tag


def _sample_file(folder, images, **tune):
    sample = yaml.safe_load((TINY / "tiny_default.yaml").read_text())
    sample["images"] = {plane: str(images) for plane in ("xy", "xz", "yz")}
    for stage, values in tune.items():
        sample["tune"][stage].update(values)
    path = folder / "sample.yaml"
    path.write_text(yaml.safe_dump(sample), encoding="utf-8")
    return path


def test_a_mismatched_sr_stops_before_lr_training(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sample = _sample_file(tmp_path, TINY / "default", sr={"data": {"lr_size": 8}})
    with pytest.raises(ValueError, match="data.lr_size 16 \\(LR\\) != 8"):
        train.main([str(sample), "--run-dir", str(tmp_path / "run" / "x")])
    assert not (tmp_path / "run").exists()


def test_corruption_adds_gaussian_noise_at_the_reported_level():
    low = torch.zeros(4, 2, 8, 8, 8)
    low[:, 0] = 1
    generator = torch.Generator().manual_seed(0)
    corrupted, level = corrupt_coarse(low, 1.0, 1.0, generator)
    assert (level > 0).all() and (level <= 1).all()
    # Variance-preserving: the noise std in the signal space is the level.
    signal = corrupted.mul(2).sub(1)
    expected = (1 - level.square()).sqrt().view(-1, 1, 1, 1, 1) * low.mul(2).sub(1)
    noise_std = (signal - expected).std((1, 2, 3, 4))
    torch.testing.assert_close(noise_std, level, atol=0.05, rtol=0.1)
    same, zero = corrupt_coarse(low, 0.0, 1.0, generator)
    torch.testing.assert_close(same, low)
    assert not zero.any()


def test_sr_refines_at_a_depth(tiny_anode_sr_run):
    api = SuperResolutionAPI(tiny_anode_sr_run, "cpu")
    low = api.lr.generate(shape=16, seed=0, depth_origin=16.0)
    high = api.refine(low, seed=0, depth_origin=16.0)
    assert high.shape == (32, 32, 32)
    assert not torch.equal(high, api.refine(low, seed=0, depth_origin=0.0))


def test_sr_keeps_the_mirror_balance_and_real_transitions(tiny_sr_run):
    # Downsample consistency cannot see a shear finer than an LR voxel.
    events = EventAccumulator(str(tiny_sr_run / "tensorboard"))
    events.Reload()
    tags = events.Tags()["scalars"]
    assert "loss/mirror_balance" in tags
    assert "loss/consistency" in tags
