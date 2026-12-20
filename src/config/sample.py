from pathlib import Path

from src.axes import PLANES
from src.config.build import build_config, merge, parse, to_dict
from src.config.io import PROJECT_ROOT, load_yaml, resolve_path, shorten_path
from src.config.schema import STAGES, Sample
from src.data.depth import measure_extent
from src.data.images import infer_num_phases, load_images

SAMPLES_DIR = PROJECT_ROOT / "config" / "samples"


def find_sample(sample):
    path = Path(sample).expanduser()
    if path.suffix not in (".yaml", ".yml"):
        path = SAMPLES_DIR / f"{sample}.yaml"
    if not path.is_file():
        names = ", ".join(sorted(p.stem for p in SAMPLES_DIR.glob("*.yaml")))
        raise FileNotFoundError(f"sample not found: {path} (available: {names})")
    return path


def load_sample(sample):
    path = find_sample(sample)
    try:
        values = to_dict(parse(Sample, load_yaml(path)))
    except ValueError as error:
        raise ValueError(
            f"{path.name}: {error}; see config/samples/default.yaml."
        ) from None
    images = {}
    for plane in PLANES:
        if plane in values["images"]:
            folders = values["images"][plane]
            folders = [folders] if isinstance(folders, str) else folders
            images[plane] = [shorten_path(folder) for folder in folders]
    values["images"] = images
    values["tune"] = values["tune"] or {}
    values["name"] = path.stem
    return values


def build_stage_configs(sample):
    """The LR and SR configs of a loaded sample."""
    folders = {
        plane: [resolve_path(folder) for folder in plane_folders]
        for plane, plane_folders in sample["images"].items()
    }
    num_phases = sample.get("num_phases")
    images = load_images(folders, num_phases)
    data = {
        "images": sample["images"],
        "num_phases": infer_num_phases(images) if num_phases is None else num_phases,
        "sr_size": sample["sr_size"],
        "lr_size": sample["lr_size"],
        "depth_extent": measure_extent(images),
    }
    configs = {}
    for stage in STAGES:
        values = {"stage": stage, "nickname": sample["name"], "data": data}
        configs[stage] = build_config(merge(values, sample["tune"].get(stage) or {}))
    return configs
