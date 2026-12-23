"""A section score of the EMA weights, logged at every export. It only reports:
the export is always the last EMA."""

from itertools import repeat

import numpy as np
import torch

from src.axes import AXIS_NAMES, PLANE_DIRECTIONS, PLANES
from src.data.crops import Crops
from src.rng import make_generator
from src.sampling.sampler import sample_patch
from src.stats.labels import tooth_rate
from src.stats.sections import (
    SectionErrors,
    compare_sections,
    half_split_errors,
    label_sections,
    pick_sections,
    section_statistics,
    structure_score,
)
from src.stats.volume import lr_mse

# Fixed crops and seeds, so every evaluation meets the same data and noise.
REFERENCE_CROPS = 64


class SectionScore:
    """Two-point correlation, chord lengths and cluster splits of generated
    sections against fixed real crops, each error over the real data's own
    split-half error ("structure"; lower is better), and the one-voxel teeth
    along each axis over those of the real crops ("teeth"; 1 matches)."""

    def __init__(self, trainer, state=None):
        self.trainer = trainer
        generator = make_generator(0)
        reference = {
            axis: _crop_reference(sampler, generator)
            for axis, sampler in trainer.samplers.items()
        }
        self.real, self.noise = {}, {}
        teeth = []
        for axis, crops in reference.items():
            sections = label_sections(crops.images)
            self.real[axis] = section_statistics(sections)
            self.noise[axis] = half_split_errors(sections)
            # Not from sections: their random tie-breaking adds teeth of its own.
            teeth.append(_section_teeth(crops.images, axis))
        self.real_teeth = _mean_by_direction(teeth)
        self.depths = _spread_depths(
            [reference[axis] for axis in trainer.side_axes],
            trainer.config.train.evaluation_volumes,
        )
        # The LR volumes SR refines; a resume restores them.
        self.low = None
        if state is not None:
            self.low = state["low"]
        elif trainer.config.stage == "sr":
            self.low = [
                trainer.bank.sample(seed, *depth)
                for seed, depth in enumerate(self.depths)
            ]

    def state_dict(self):
        return {"low": self.low}

    def __call__(self):
        """The scores of the EMA weights, none without evaluation volumes."""
        if not self.depths:
            return {}
        trainer = self.trainer
        volumes = [
            sample_patch(
                trainer.ema,
                trainer.config,
                trainer.device,
                seed=seed,
                origin=origin,
                extent=extent,
                low=low,
            )
            for seed, ((origin, extent), low) in enumerate(
                zip(self.depths, self.low or repeat(None))
            )
        ]
        scores = self.score(volumes)
        if self.low is not None:
            errors = [lr_mse(*pair) for pair in zip(volumes, self.low, strict=True)]
            scores["lr_mse"] = float(np.mean(errors))
        return scores

    def score(self, volumes):
        """Section errors of uint8 label volumes against the reference."""
        errors, structure, teeth = [], {}, []
        for axis, real in self.real.items():
            sections = pick_sections(volumes, axis, self.trainer.num_phases)
            plane_errors = compare_sections(real, section_statistics(sections))
            errors.append(plane_errors)
            structure[PLANES[axis]] = structure_score(plane_errors, self.noise[axis])
            teeth.append(_section_teeth(sections, axis))
        teeth = _mean_by_direction(teeth)
        return {
            **SectionErrors(*np.mean(errors, axis=0).tolist())._asdict(),
            "structure": float(np.mean(list(structure.values()))),
            **{f"structure_{plane}": score for plane, score in structure.items()},
            **{
                f"teeth_{name}": teeth[name] / rate if rate else None
                for name, rate in self.real_teeth.items()
            },
        }


def _crop_reference(sampler, generator):
    """Real crops of one plane, split over every folder so none goes unscored."""
    folders = len(sampler.folder_images)
    parts = [
        sampler.sample(len(share), generator, folder)
        for folder, share in enumerate(np.array_split(range(REFERENCE_CROPS), folders))
        if len(share)
    ]
    return Crops(
        images=torch.cat([crops.images for crops in parts]),
        depth_origins=torch.cat([crops.depth_origins for crops in parts]),
        depth_extents=torch.cat([crops.depth_extents for crops in parts]),
    )


def _spread_depths(side_crops, count):
    """The depth (origin, extent) of each scored volume, evenly spread over
    those of the side crops: a few random ones often crowd at one end."""
    depths = sorted(
        depth
        for crops in side_crops
        for depth in zip(crops.depth_origins.tolist(), crops.depth_extents.tolist())
    )
    return [
        depths[(2 * index + 1) * len(depths) // (2 * count)] for index in range(count)
    ]


def _section_teeth(sections, axis):
    """The tooth rate of one plane's sections along its two directions."""
    labels = sections.argmax(1)
    directions = PLANE_DIRECTIONS[PLANES[axis]]
    return {name: tooth_rate(labels, dim) for dim, name in enumerate(directions, 1)}


def _mean_by_direction(planes):
    """Mean rate per axis over the planes that contain it."""
    return {
        name: float(np.mean([rates[name] for rates in planes if name in rates]))
        for name in AXIS_NAMES
        if any(name in rates for rates in planes)
    }
