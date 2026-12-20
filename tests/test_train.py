import train
from src.train.loop import DONE


def test_train_cli_writes_both_stages(tiny_sample, tmp_path):
    train.main(
        [
            str(tiny_sample),
            "--run-dir",
            str(tmp_path / "cli"),
            "--device",
            "cpu",
        ]
    )
    for stage in ("lr", "sr"):
        run_dir = tmp_path / f"cli-{stage}"
        for name in ("train.yaml", "generator.pt", DONE, "tensorboard"):
            assert (run_dir / name).exists(), name
        assert list((run_dir / "tensorboard").glob("events.*"))
