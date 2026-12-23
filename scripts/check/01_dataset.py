import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.check.common import (
    add_out_argument,
    add_seed_argument,
    find_export,
    make_results_folder,
)
from scripts.check.figures import show_labels
from src.axes import PLANE_DIRECTIONS, PORE_PHASE
from src.config.sample import build_stage_configs, find_sample, load_sample
from src.console import field, path_field, section
from src.data.crops import CropSampler
from src.data.resize import resize_phases
from src.export import export_config, read_export
from src.train.run import training_images

SAMPLES = 4
# Figure layout in inches.
PANEL = 1.9
PAIR_GAP = 0.05
CROP_GAP = 0.3
LABEL_WIDTH = 0.6
MARGIN = 0.1
TITLE_HEIGHT = 0.4
FRACTION_HEIGHT = 0.3
LEGEND_HEIGHT = 0.4


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Show the same training crops at the LR and SR grids."
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--run",
        type=Path,
        help="Use the data saved with this training run (run/NAME, NAME, "
        "NAME-lr or NAME-sr).",
    )
    source.add_argument(
        "--sample",
        default="real",
        help="Name in config/samples/ or a sample YAML path (default: real).",
    )
    add_seed_argument(parser)
    add_out_argument(parser)
    preview_dataset(parser.parse_args(argv))


def preview_dataset(args):
    section("Training crops")
    make_results_folder(args, __file__)
    config, path, name = read_source(args)
    path_field("Config", path)
    data = config.data
    planes = training_images(config)
    crop = data.sr_size
    for label, size in (("LR", data.lr_size), ("SR", crop)):
        field(label, f"{crop} px -> {size}x{size} (1 cell = {crop / size:g} px)")
    for plane, images in planes.items():
        count = sum(map(len, images.images))
        field(plane, f"{count} image" if count == 1 else f"{count} images")
    fig = crop_figure(planes, data, args.seed)
    fig.suptitle(
        f"{name}: {crop} px crops, left LR {data.lr_size}x{data.lr_size}, "
        f"right SR {crop}x{crop}",
        y=1 - 0.08 / fig.get_figheight(),
        va="top",
    )
    output = args.out / "crops.png"
    fig.savefig(output, dpi=150)
    path_field("Preview", output)
    plt.close(fig)


def read_source(args):
    """The LR config, the file it comes from and the name of the data."""
    if args.run is None:
        path = find_sample(args.sample)
        config = build_stage_configs(load_sample(path))["lr"]
        return config, path, path.stem
    path = find_export(args.run, "lr")
    return export_config(read_export(path, "lr")), path, path.parent.name


def crop_figure(planes, data, seed):
    """A row of random crops per plane, each as an LR/SR pair under its phase
    fractions."""
    # In inches: a narrow gap inside each pair, a wider one between pairs.
    pair = 2 * PANEL + PAIR_GAP
    row_height = FRACTION_HEIGHT + PANEL
    width = LABEL_WIDTH + SAMPLES * pair + (SAMPLES - 1) * CROP_GAP + MARGIN
    height = TITLE_HEIGHT + len(planes) * row_height + LEGEND_HEIGHT
    fig = plt.figure(figsize=(width, height))

    def place(x, y):
        return x / width, y / height

    seeds = np.random.RandomState(seed)
    for row, (plane, images) in enumerate(planes.items()):
        sampler = CropSampler(images, data.sr_size, data.sr_size, data.num_phases)
        down, right = PLANE_DIRECTIONS[plane]
        top = height - TITLE_HEIGHT - row * row_height - FRACTION_HEIGHT
        fig.text(
            *place(LABEL_WIDTH / 2, top - PANEL / 2),
            f"{plane}\n\n{down} ↓\n{right} →",
            ha="center",
            va="center",
        )
        for column in range(SAMPLES):
            generator = torch.Generator().manual_seed(int(seeds.randint(2**31)))
            high = sampler.sample(1, generator).images
            low = resize_phases(high, (data.lr_size,) * 2)
            left = LABEL_WIDTH + column * (pair + CROP_GAP)
            fractions = high[0].mean((1, 2)).tolist()
            fig.text(
                *place(left + pair / 2, top + 0.05),
                " / ".join(f"{fraction:.0%}" for fraction in fractions),
                ha="center",
                va="bottom",
                fontsize=9,
            )
            for index, image in enumerate((low, high)):
                corner = place(left + index * (PANEL + PAIR_GAP), top - PANEL)
                panel = fig.add_axes((*corner, *place(PANEL, PANEL)))
                show_labels(panel, image[0].argmax(0), data.num_phases, "")
    add_legend(fig, data.num_phases)
    return fig


def add_legend(fig, num_phases):
    # The gray that show_labels gives each phase.
    grays = plt.get_cmap("gray")((np.arange(num_phases) + 0.5) / num_phases)
    fig.legend(
        handles=[
            Patch(
                color=gray,
                label=f"phase {phase} (pore)"
                if phase == PORE_PHASE
                else f"phase {phase}",
            )
            for phase, gray in enumerate(grays)
        ],
        loc="lower center",
        ncol=num_phases,
        frameon=False,
    )


if __name__ == "__main__":
    main()
