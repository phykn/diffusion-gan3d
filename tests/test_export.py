import pytest
import torch

from src.api import LowResolutionAPI
from src.export import FORMAT, VERSION, read_export


def test_export_has_the_spec_keys(tiny_lr_run):
    payload = read_export(tiny_lr_run, "lr")
    assert set(payload) == {"format", "version", "stage", "step", "config", "model"}
    assert (payload["format"], payload["version"], payload["stage"]) == (
        FORMAT,
        VERSION,
        "lr",
    )
    assert payload["step"] == 1
    assert all(value.device.type == "cpu" for value in payload["model"].values())


def test_plain_state_dict_is_not_an_export(tiny_lr_run, tmp_path):
    state = read_export(tiny_lr_run, "lr")["model"]
    path = tmp_path / "generator.pt"
    torch.save(state, path)
    with pytest.raises(ValueError, match=f"not a v{VERSION} LR export"):
        LowResolutionAPI(path, device="cpu")
    with pytest.raises(ValueError, match=f"not a v{VERSION} SR export"):
        read_export(tiny_lr_run, "sr")
