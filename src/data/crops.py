from dataclasses import dataclass

import numpy as np
import torch

from src.data.phases import encode_phases
from src.data.resize import resize_phases


@dataclass(frozen=True)
class Crops:
    images: torch.Tensor
    depth_origins: torch.Tensor
    depth_extents: torch.Tensor


class CropSampler:
    def __init__(self, plane, sr_size, patch_size, num_phases):
        self.folder_images = plane.images
        self.sr_size = sr_size
        self.patch_size = patch_size
        self.num_phases = num_phases
        for images, paths in zip(plane.images, plane.paths):
            for image, path in zip(images, paths):
                if sr_size > min(image.shape):
                    raise ValueError(
                        f"sr_size {sr_size} does not fit inside {path} "
                        f"({image.shape[0]}x{image.shape[1]})."
                    )

    def sample(self, count, generator, folder=None):
        if folder is None:
            folder = self._draw(len(self.folder_images), generator)
        images = self.folder_images[folder]
        picks = torch.randint(len(images), (count,), generator=generator).tolist()
        size = self.sr_size
        crops, top_rows, image_heights = [], [], []
        for pick in picks:
            image = images[pick]
            height, width = image.shape
            # The crop's centre is uniform over the rows, then the crop is moved
            # inside. Uniform tops would nearly skip the rows at the surface and
            # the substrate: of 256 rows, the first in 1 of 129 crops.
            top = self._draw(height + 1, generator) - size // 2
            top = min(max(top, 0), height - size)
            left = self._draw(width - size + 1, generator)
            crops.append(image[top : top + size, left : left + size])
            top_rows.append(float(top))
            image_heights.append(float(height))
        labels = torch.from_numpy(np.stack(crops))
        fractions = encode_phases(labels, self.num_phases)
        return Crops(
            images=resize_phases(fractions, (self.patch_size,) * 2),
            depth_origins=torch.tensor(top_rows),
            depth_extents=torch.tensor(image_heights),
        )

    @staticmethod
    def _draw(limit, generator):
        return int(torch.randint(limit, (), generator=generator))
