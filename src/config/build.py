from collections.abc import Mapping

from pydantic import ValidationError
from pydantic_core import to_jsonable_python

from src.config.schema import CONFIG_TYPES, STAGES


def build_config(values):
    stage = values.get("stage") if isinstance(values, Mapping) else None
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {', '.join(STAGES)}.")
    config = parse(CONFIG_TYPES[stage], values)
    _validate_sizes(config)
    _validate_model(config)
    _validate_diffusion(config)
    _validate_depth(config)
    return config


def parse(settings_type, values):
    try:
        return settings_type.model_validate(freeze(values))
    except ValidationError as error:
        problems = (
            f"{'.'.join(map(str, problem['loc']))}: {problem['msg']}"
            for problem in error.errors()
        )
        raise ValueError("; ".join(problems)) from None


def change_setting(config, path, value):
    values = to_dict(config)
    section = values
    *section_names, key = path.split(".")
    for name in section_names:
        section = section.get(name) if isinstance(section, dict) else None
    if not isinstance(section, dict) or key not in section:
        raise ValueError(f"unknown setting: {path}")
    section[key] = value
    return build_config(values)


def merge(values, overrides):
    """values with overrides merged in, section by section (a new dict)."""
    result = dict(values)
    for key, override in overrides.items():
        if isinstance(override, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = merge(result[key], override)
        else:
            result[key] = override
    return result


def to_dict(value):
    return to_jsonable_python(value)


def freeze(value):
    if isinstance(value, Mapping):
        return {key: freeze(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item) for item in value)
    return value


def _validate_sizes(config):
    data = config.data
    if data.sr_size % data.lr_size or data.sr_size // data.lr_size < 2:
        raise ValueError(
            f"sr_size ({data.sr_size}) must be an integer multiple (2 or more) of "
            f"lr_size ({data.lr_size})."
        )


def _validate_model(config):
    levels = len(config.model.generator.channels)
    if config.patch_size % 2 ** (levels - 1):
        raise ValueError(
            "the patch size must be divisible by the generator's downsampling."
        )


def _validate_diffusion(config):
    schedule = config.model.diffusion
    if not schedule.beta_min < schedule.beta_max:
        raise ValueError("model.diffusion.beta_min must be below beta_max.")


def _validate_depth(config):
    # Each generated volume takes its depth from one side crop of the batch.
    if not set(config.data.images) - {"xy"}:
        raise ValueError("training needs xz or yz images: they carry the depth.")
    if config.train.volume_batch_size > config.train.real_batch_size:
        raise ValueError("train.volume_batch_size must not exceed real_batch_size.")
