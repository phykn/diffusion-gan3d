"""Training crops: which rows they show."""

import numpy as np
import torch

from src.data.crops import CropSampler
from src.data.images import PlaneImages


def test_crops_reach_the_first_and_last_rows_as_often_as_half_the_middle():
    rows = np.repeat(np.arange(64, dtype=np.uint8)[:, None], 64, axis=1)
    plane = PlaneImages((("rows.png",),), ((rows,),))
    sampler = CropSampler(plane, sr_size=16, patch_size=16, num_phases=64)
    crops = sampler.sample(2000, torch.Generator().manual_seed(0))
    tops = crops.depth_origins.long()
    assert torch.equal(crops.images.argmax(1)[:, 0, 0], tops)
    seen = torch.stack([(tops <= row) & (row < tops + 16) for row in range(64)])
    share = seen.float().mean(1)
    # Uniform tops would show these two rows 1/16 as often as the middle.
    assert min(share[0], share[-1]) > 0.4 * share[24:40].mean()
