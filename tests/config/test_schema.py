import pytest

from src.config.build import build_config, change_setting, to_dict
from src.config.schema import LRConfig


def _values(**data):
    return {
        "stage": "lr",
        "data": {
            "images": {"xy": ["data"], "xz": ["data"], "yz": ["data"]},
            "num_phases": 2,
            "sr_size": 32,
            "lr_size": 16,
        }
        | data,
    }


def test_defaults_and_round_trip():
    config = build_config(_values())
    assert isinstance(config, LRConfig)
    assert config.train.total_steps == 10000
    assert build_config(to_dict(config)) == config


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"trian": {}}, "trian"),
        ({"train": {"total_steps": 0}}, "train.total_steps"),
        ({"train": {"total_steps": "many"}}, "train.total_steps"),
        ({"loss": {"gradient_penalty": -1.0}}, "loss.gradient_penalty"),
        ({"optim": {"ema_decay": 1.0}}, "optim.ema_decay"),
        ({"loss": {"mirror_balance": {"wieght": 1.0}}}, "loss.mirror_balance.wieght"),
        ({"model": {"critic": {"channels": [32]}}}, "model.critic.channels"),
        (
            {"model": {"diffusion": {"beta_min": 5.0, "beta_max": 5.0}}},
            "model.diffusion.beta_min",
        ),
        ({"data": _values()["data"] | {"sr_size": 24}}, "integer multiple"),
        ({"data": _values()["data"] | {"sr_size": 16}}, "integer multiple"),
        ({"data": _values()["data"] | {"images": {"xy": ["data"]}}}, "xz or yz"),
    ],
)
def test_errors_name_the_key(change, message):
    with pytest.raises(ValueError, match=message):
        build_config(_values() | change)


def test_missing_data_key():
    values = _values()
    del values["data"]["sr_size"]
    with pytest.raises(ValueError, match="data.sr_size"):
        build_config(values)


def test_change_setting():
    config = change_setting(build_config(_values()), "train.total_steps", 3)
    assert config.train.total_steps == 3
    assert config.data.scale == 2
    with pytest.raises(ValueError, match="unknown setting"):
        change_setting(config, "train.r1_every_steps", 1)
