from pathlib import Path

import yaml

from src.config.build import parse, to_dict
from src.config.schema import GenerationSettings

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _FlowListDumper(yaml.SafeDumper):
    """Keeps lists such as channels: [16, 32] on one line."""

    def represent_sequence(self, tag, sequence, flow_style=None):
        return super().represent_sequence(tag, sequence, flow_style=True)


def resolve_path(path):
    """An absolute path; a relative one starts at the project root."""
    return (PROJECT_ROOT / Path(path).expanduser()).resolve()


def shorten_path(path):
    """The path relative to the project root when it lies inside."""
    resolved = resolve_path(path)
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def load_yaml(path):
    path = Path(path)
    try:
        with path.open(encoding="utf-8") as file:
            data = yaml.safe_load(file)
    except yaml.YAMLError as error:
        raise ValueError(f"invalid YAML: {path}") from error
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def dump_yaml(data):
    """YAML text with a blank line between the top-level sections."""
    sections = (
        yaml.dump({key: value}, Dumper=_FlowListDumper, sort_keys=False)
        for key, value in to_dict(data).items()
    )
    return "\n".join(sections)


def load_generation_settings():
    return parse(
        GenerationSettings, load_yaml(PROJECT_ROOT / "config" / "generation.yaml")
    )
