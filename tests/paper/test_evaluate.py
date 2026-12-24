"""Smoke tests: the paper scripts on tiny runs write results and figures."""

import json
from pathlib import Path

import pytest
import torch

from paper.scripts import (
    evaluate_heldout,
    evaluate_lr,
    evaluate_simulated,
    evaluate_sr,
    make_figures,
)
from paper.scripts.anchors import nested_plane_order, pool_similarity
from paper.scripts.common import (
    cache_dir,
    cached,
    describe_crops,
    make_reference,
    real_crops,
    training_image,
)
from paper.scripts.evaluate_sr import lr_agreement, upsample_linear, upsample_nearest
from src.config.sample import build_stage_configs, load_sample

ROOT = Path(__file__).parents[2]
ASSETS = ROOT / "paper" / "assets"
FIGURES = {
    "01-training-data.png",
    "lr-training.png",
    "lr-anchor.png",
    "sr-training.png",
    "sr-sections.png",
    "sr-volume.png",
    "tiny_anode-profile.png",
    "tiny_anode-sections.png",
    "tiny_anode-volume.png",
    "overview.png",
}


@pytest.fixture(scope="module")
def results(tiny_lr_run, tiny_sr_run, tiny_anode_sr_run, tmp_path_factory):
    out = tmp_path_factory.mktemp("paper")
    common = ("--device", "cpu", "--smoke", "--out", str(out))
    evaluate_lr.main(["--run", str(tiny_lr_run), *common])
    evaluate_sr.main(["--run", str(tiny_sr_run), *common])
    evaluate_simulated.main(["--run", str(tiny_anode_sr_run), *common])
    return out


def test_reuse_reads_the_cached_volumes(results, tiny_lr_run, monkeypatch):
    def sample(*args, **options):
        raise AssertionError("--reuse generated a volume.")

    monkeypatch.setattr(evaluate_lr.LowResolutionAPI, "generate", sample)
    path = results / "lr-results.json"
    first = path.read_text(encoding="utf-8")
    evaluate_lr.main(
        ["--run", str(tiny_lr_run), "--device", "cpu", "--smoke", "--reuse"]
        + ["--out", str(results)]
    )

    assert path.read_text(encoding="utf-8") == first


def test_figures_from_smoke_results(results, tmp_path):
    make_figures.main(["--results", str(results), "--out", str(tmp_path)])

    # Only a held-out comparison, which another test may have added, brings this one.
    assert {path.name for path in tmp_path.iterdir()} - {"tortuosity.png"} == FIGURES


def test_a_full_evaluation_refuses_a_smoke_cache(results, tiny_lr_run):
    with pytest.raises(SystemExit, match="--smoke volumes"):
        evaluate_lr.main(
            ["--run", str(tiny_lr_run), "--device", "cpu", "--reuse"]
            + ["--out", str(results)]
        )


def close(actual, expected, path=()):
    """Nested results equal up to float rounding of the stored JSON."""
    if isinstance(expected, dict):
        assert set(actual) == set(expected), path
        for key in expected:
            close(actual[key], expected[key], (*path, key))
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for index, (a, b) in enumerate(zip(actual, expected, strict=True)):
            close(a, b, (*path, index))
    else:
        assert actual == pytest.approx(expected, rel=1e-6, abs=1e-9), path


def test_the_real_crops_are_those_behind_the_assets():
    """Structure scores divide by the real crops' half-split errors, so the
    evaluation must draw the same crops as the runs in paper/assets."""
    configs = build_stage_configs(load_sample("real"))
    lr, sr = configs["lr"], configs["sr"]
    actual = {
        "lr": describe_crops(make_reference(real_crops(lr, lr.data.lr_size)))
        | {"tilt_phase1": evaluate_lr.real_tilt(training_image(lr), lr)},
        "sr": evaluate_sr.real_summary(make_reference(real_crops(sr, sr.data.sr_size))),
    }
    for stage, summary in actual.items():
        expected = json.loads((ASSETS / f"{stage}-results.json").read_text())["real"]
        close(summary, expected, (stage,))


def test_a_full_evaluation_clears_the_smoke_marker(tmp_path):
    run = tmp_path / "run"
    cache = cache_dir(tmp_path, run, smoke=True)
    cache_dir(tmp_path, run, smoke=False)
    (cache / "lr.pt").touch()
    # The full volumes now in the cache open as full volumes again.
    assert cache_dir(tmp_path, run, smoke=False) == cache
    with pytest.raises(SystemExit, match="holds full volumes"):
        cache_dir(tmp_path, run, smoke=True)


def test_reuse_keeps_same_named_runs_separate(tmp_path):
    first = tmp_path / "a" / "run-sr"
    second = tmp_path / "b" / "run-sr"
    first_cache = cache_dir(tmp_path, first, smoke=True) / "lr.pt"
    second_cache = cache_dir(tmp_path, second, smoke=True) / "lr.pt"
    assert cached(first_cache, True, lambda: [1]) == [1]
    assert cached(second_cache, True, lambda: [2]) == [2]
    assert cached(first_cache, True, lambda: [3]) == [1]


def test_upsampling_baselines_keep_lr_labels():
    low = torch.nn.functional.one_hot(torch.randint(2, (4, 4, 4)), 2)
    low = low.movedim(-1, 0).float()

    nearest = upsample_nearest(low, 2)
    assert nearest.shape == (8, 8, 8)
    assert lr_agreement(nearest, low) == 1.0
    assert upsample_linear(low, 2).shape == (8, 8, 8)
    assert upsample_nearest(low, 3).shape == (12, 12, 12)


def test_heldout_volumes_equal_to_the_generated_mean_have_no_error():
    generated = {"mean": 2.0, "std": 0.2}

    same = evaluate_heldout.compare_means(generated, 4, [1.9, 2.1])
    assert same["error_percent"] == pytest.approx(0)
    # sqrt(0.04 / 4 + 0.02 / 2) / 2
    assert same["error_sem"] == pytest.approx(100 * 0.02**0.5 / 2)
    assert evaluate_heldout.compare_means(generated, 4, [2.4, 2.6])[
        "error_percent"
    ] == pytest.approx(-20)


def test_heldout_evaluation_measures_every_volume(results, tiny_anode):
    volumes = tiny_anode.parent / "data" / "volumes"
    path = results / "tiny_anode-results.json"
    evaluate_heldout.main(
        ["--results", str(path), "--volumes", str(volumes), "--device", "cpu"]
    )

    written = json.loads((results / "tiny_anode-heldout.json").read_text())
    assert all(len(values) == 2 for values in written["heldout"].values())
    # These volumes supplied the training sections, so each finds itself.
    for match in written["closest_training_match"]["heldout"].values():
        assert match["mean"] == pytest.approx(1)


def test_the_tortuosity_figure_needs_a_heldout_comparison(results, tmp_path):
    evaluated = {
        "tortuosity_phase0": {
            axis: {"generated": {"mean": 1.5, "std": 0.1}, "real_values": [1.4, 1.6]}
            for axis in "zyx"
        }
    }
    heldout = {
        "heldout": {f"tortuosity_{axis}": [1.4, 1.5] for axis in "zyx"}
        | {"fraction_0": [0.5, 0.5]},
        "tortuosity_error": {
            axis: {"sr": {"error_percent": 1.0, "error_sem": 0.5}} for axis in "zyx"
        },
    }
    run = json.loads((results / "tiny_anode-results.json").read_text())["run"]
    (tmp_path / "a-results.json").write_text(json.dumps({"run": run, "sr": evaluated}))
    (tmp_path / "a-heldout.json").write_text(json.dumps(heldout))

    make_figures.render_tortuosity(tmp_path, ["a"], tmp_path / "tortuosity.png")

    assert (tmp_path / "tortuosity.png").is_file()


def test_nested_plane_order_covers_every_plane_in_nested_prefixes():
    order = nested_plane_order(8)

    assert sorted(order) == list(range(8))
    assert order[0] == 4
    assert set(order[:2]) <= set(order[:4])


def test_pool_similarity_rewards_coarse_match():
    target = torch.zeros((8, 8), dtype=torch.long)
    shifted = target.clone()
    shifted[0, 0] = 1

    assert pool_similarity(target, target) == 1.0
    assert pool_similarity(shifted, target) == pytest.approx(1 - 1 / 64)
