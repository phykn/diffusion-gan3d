"""The export is the last EMA; the section score is only logged."""

from src.config.build import change_setting
from src.export import read_export
from src.train.run import train_stage


def test_generator_is_the_last_step(tiny_configs, tmp_path):
    config = change_setting(tiny_configs["lr"], "train.total_steps", 2)
    config = change_setting(config, "train.structure_every_steps", 0)
    run = train_stage(config, "cpu", tmp_path / "last")
    assert read_export(run, "lr")["step"] == 2
    snapshots = sorted(p.name for p in (run / "checkpoints").glob("generator_*.pt"))
    assert snapshots == ["generator_00000001.pt", "generator_00000002.pt"]
    assert not (run / "selection").exists()
