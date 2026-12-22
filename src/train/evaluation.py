"""A section score of the EMA weights, logged at every export. It only reports:
the export is always the last EMA."""

import numpy as np
import torch

from src.axes import AXIS_NAMES, PLANE_DIRECTIONS, PLANES
from src.data.resize import downsample
from src.rng import make_generator
from src.sampling.inputs import DepthPlacement, TileInputs
from src.sampling.plan import choose_sr_margin, make_plan
from src.sampling.sampler import Predictor, TileSampler
from src.stats.labels import tooth_rate
from src.stats.sections import (
    SectionErrors,
    compare_sections,
    half_split_errors,
    label_sections,
    section_statistics,
)

# Fixed crops and seeds, so every evaluation meets the same data and noise.
REFERENCE_CROPS = 64


def build_reference(samplers):
    """Real crops per plane axis, identical for every run on this data."""
    generator = make_generator(0)
    reference = {}
    for axis, sampler in sorted(samplers.items()):
        folders = len(sampler.folder_images)
        counts = [len(c) for c in np.array_split(range(REFERENCE_CROPS), folders)]
        # Split the crops over every folder, so no folder goes unscored.
        parts = [
            sampler.sample(count, generator, folder)
            for folder, count in enumerate(counts)
            if count
        ]
        reference[axis] = {
            "images": torch.cat([crops.images for crops in parts]).cpu(),
            "depth_origins": torch.cat([crops.depth_origins for crops in parts]),
            "depth_extents": torch.cat([crops.depth_extents for crops in parts]),
        }
    return reference


class SectionScore:
    """Two-point correlation, chord lengths and cluster splits of generated
    sections against fixed real crops, each error over the real data's own
    split-half error ("structure"; lower is better), and the one-voxel teeth
    along each axis over those of the real crops ("teeth"; 1 matches)."""

    def __init__(self, trainer, state=None):
        self.reference = build_reference(trainer.samplers)
        self.count = trainer.config.train.evaluation_volumes
        self.real, self.noise = {}, {}
        real_teeth = []
        for axis, plane in self.reference.items():
            images = label_sections(plane["images"])
            self.real[axis] = section_statistics(images)
            self.noise[axis] = half_split_errors(images)
            # Not from images: their random tie-breaking adds teeth of its own.
            real_teeth.append(section_teeth(plane["images"], axis))
        self.real_teeth = mean_by_direction(real_teeth)
        # SR scores the first volumes of the initial bank; a resume restores
        # them, since its bank has been refreshed since.
        self.inputs = None
        if state is not None:
            self.inputs = state["inputs"]
        elif trainer.config.stage == "sr":
            bank = trainer.bank
            self.inputs = (
                bank.volumes[: self.count].clone(),
                bank.depth_origins[: self.count].clone(),
                bank.depth_extents[: self.count].clone(),
            )

    def state_dict(self):
        return {"inputs": self.inputs}

    def depths(self):
        """The depth (origin, extent) of each scored volume, cycling over the
        side crops."""
        if self.inputs is not None:
            _, origins, extents = self.inputs
            return [
                (float(origins[i % len(origins)]), float(extents[i % len(origins)]))
                for i in range(self.count)
            ]
        axes = [axis for axis in self.reference if axis != 0]
        depths = []
        for index in range(self.count):
            plane = self.reference[axes[index % len(axes)]]
            crop = index // len(axes) % REFERENCE_CROPS
            depths.append(
                (
                    float(plane["depth_origins"][crop]),
                    float(plane["depth_extents"][crop]),
                )
            )
        return depths

    @torch.no_grad()
    def __call__(self, trainer):
        if not self.count:
            return {}
        config = trainer.config
        patch = config.patch_size
        predictor = Predictor(trainer.ema, trainer.diffusion, config, trainer.device)
        sampler = TileSampler(predictor)
        if self.inputs is None:
            margin = trainer.ema.downsample_factor
        else:
            margin = choose_sr_margin(config.data.scale)
        plan = make_plan((patch,) * 3, patch, margin, 0)
        volumes, errors = [], []
        for index, (origin, extent) in enumerate(self.depths()):
            depth = DepthPlacement(config, origin, extent)
            low = None
            if self.inputs is not None:
                low = self.inputs[0][index % len(self.inputs[0])]
            inputs = TileInputs(config, plan, trainer.device, depth, low=low)
            volume = sampler.sample(plan, seed=index, inputs=inputs)
            volumes.append(volume)
            if low is not None:
                errors.append(lr_mse(volume, low))
        result = self.score(volumes)
        if errors:
            result["lr_mse"] = float(np.mean(errors))
        return result

    def score(self, volumes):
        """Section errors of uint8 label volumes against the reference."""
        errors = {name: [] for name in SectionErrors._fields}
        structure, teeth = {}, []
        for axis, plane in self.reference.items():
            fake = pick_sections(volumes, axis, plane["images"].shape[1])
            values = compare_sections(self.real[axis], section_statistics(fake))
            for name, value in values._asdict().items():
                errors[name].append(value)
            structure[PLANES[axis]] = float(
                np.mean(
                    [
                        value / scale
                        for value, scale in zip(values, self.noise[axis], strict=True)
                    ]
                )
            )
            teeth.append(section_teeth(fake, axis))
        teeth = mean_by_direction(teeth)
        return {
            **{name: float(np.mean(values)) for name, values in errors.items()},
            "structure": float(np.mean(list(structure.values()))),
            **{f"structure_{plane}": value for plane, value in structure.items()},
            **{
                f"teeth_{name}": teeth[name] / real if real else None
                for name, real in self.real_teeth.items()
            },
        }


def section_teeth(sections, axis):
    """The tooth rate of one plane's one-hot sections along its two directions."""
    labels = sections.argmax(1)
    directions = PLANE_DIRECTIONS[PLANES[axis]]
    return {name: tooth_rate(labels, dim) for dim, name in enumerate(directions, 1)}


def mean_by_direction(planes):
    """Mean rate per axis over the planes that contain it."""
    return {
        name: float(np.mean([rates[name] for rates in planes if name in rates]))
        for name in AXIS_NAMES
        if any(name in rates for rates in planes)
    }


def pick_sections(volumes, axis, phases):
    """One-hot sections along axis, evenly spaced over all volumes' slices."""
    depth = volumes[0].shape[axis]
    total = len(volumes) * depth
    # A fixed count bounds the cost and still outnumbers the real crops.
    count = min(2 * REFERENCE_CROPS, total)
    indices = torch.linspace(0, total - 1, count).round().long().tolist()
    labels = torch.stack(
        [volumes[index // depth].select(axis, index % depth) for index in indices]
    )
    return torch.nn.functional.one_hot(labels.long(), phases).movedim(-1, 1).float()


def lr_mse(high, low):
    """MSE between downsampled HR labels and the LR fractions they refine."""
    shape = tuple(low.shape[-3:])
    coarse = torch.cat(
        [downsample((high == phase)[None, None], shape) for phase in range(len(low))],
        1,
    )
    return float((coarse[0] - low).square().mean())
