import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import to_rgba_array
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from paper.scripts.anchors import DISTANCES
from paper.scripts.common import (
    cache_dir,
    load_config,
    read_metrics,
    real_crops,
    training_image,
)
from paper.scripts.drawing import (
    ANODE_COLORS,
    INK,
    PHASE_COLORS,
    SERIES,
    STYLE,
    draw_volume,
    fill_band,
    label_panel,
    save,
    show,
)
from paper.scripts.evaluate_anode import real_volume_paths, to_lr_grid
from paper.scripts.evaluate_sr import upsample_linear, upsample_nearest
from src.axes import PLANES
from src.config.io import resolve_path
from src.storage import load_volume

ROI_COLOR = "#F97316"
# (left, top) of the example crops drawn on the training image, beside the
# external anchor crop.
ROI_POSITIONS = ((18, 16), (536, 24))
# Moving-average window of the critic logits, in logged steps.
LOGIT_WINDOW = 200


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Render the paper figures from the evaluate_*.py results "
        "and their caches."
    )
    parser.add_argument(
        "--results",
        type=Path,
        required=True,
        help="Folder with lr-, sr- and anode-results.json and their cache/.",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="Folder for the PNG figures."
    )
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(STYLE)
    render_lr(args.results, args.out)
    render_sr(args.results, args.out)
    render_anode(args.results, args.out)


def read_results(root, stage):
    """A stage's results, its run and the folder of its cached volumes."""
    results = json.loads((root / f"{stage}-results.json").read_text(encoding="utf-8"))
    run = resolve_path(results["run"])
    return results, run, cache_dir(root, run)


# LR ----------------------------------------------------------------------


def render_lr(root, out):
    results, run, cache = read_results(root, "lr")
    config = load_config(run)
    volumes = torch.load(cache / f"step{results['step']}.pt", weights_only=True)
    external = torch.load(cache / "anchor-external.pt", weights_only=True)
    render_training_image(config, external["crop"], out / "01-training-data.png")
    render_volume(volumes[0], out / "02-generated-volume.png")
    render_sections(
        real_crops(config, config.data.lr_size),
        {"Generated": volumes[0]},
        5.8,
        out / "03-generated-slices.png",
    )
    noise = results["real"]["half_split_errors"]
    components = {
        label: [row[key] / max(noise[key], 1e-6) for row in results["evaluation"]]
        for key, label in (
            ("two_point_mae", "Two-point"),
            ("chord_tv", "Chord"),
            ("cluster_error", "Cluster"),
        )
    }
    render_training(
        results["evaluation"],
        (components, "(b) Components / real split error", None),
        read_metrics(run),
        config.train.burn_in_steps,
        2000,
        out / "lr-training.png",
    )
    render_anchor(results["anchor"], external, out / "lr-anchor.png")


def render_training_image(config, external_crop, path):
    """The training image with the example crops and the external anchor."""
    palette = np.rint(255 * to_rgba_array(PHASE_COLORS)[:, :3]).astype(np.uint8)
    image = Image.fromarray(palette[training_image(config)])
    draw = ImageDraw.Draw(image)
    size = config.data.sr_size
    for left, top in (ROI_POSITIONS[0], external_crop, ROI_POSITIONS[1]):
        draw.rectangle(
            (left, top, left + size - 1, top + size - 1), outline=ROI_COLOR, width=4
        )
    image.save(path)
    print(f"Figure: {path}")


def render_anchor(anchor, external, path):
    figure = plt.figure(figsize=(12, 5.6))
    grid = figure.add_gridspec(2, 6, height_ratios=(0.62, 1), hspace=0.3, wspace=0.45)
    top_panels = [figure.add_subplot(grid[0, column]) for column in range(6)]
    show_anchor_example(top_panels, external)
    plot_agreement(figure.add_subplot(grid[1, 0:3]), anchor["internal"])
    size = external["plane"].shape[0]
    plot_coverage(figure.add_subplot(grid[1, 3:6]), anchor["coverage"], size)
    save(figure, path)


def show_anchor_example(panels, external):
    """The external anchor inside a volume and the sections beyond it."""
    row = next(r for r in external["rows"] if r["seed"] == 0 and r["index"] != 0)
    index, anchored = row["index"], row["anchored"]
    sections = [
        ("(a) Supplied section", external["plane"]),
        ("(b) DPS, d = 0", anchored[index]),
        ("(c) Same noise, no anchor", row["baseline"][index]),
    ]
    for distance in (2, 8, 24):
        # Small volumes leave out the far sections.
        if index + distance < len(anchored):
            sections.append((f"DPS, d = {distance}", anchored[index + distance]))
    for panel, (title, section) in zip(panels, sections):
        show(panel, section, title)
    for panel in panels[len(sections) :]:
        panel.remove()


def plot_agreement(panel, rows):
    """Agreement with the reference volume by distance from an internal anchor."""
    distances = [d for d in DISTANCES if all(str(d) in r["reference"] for r in rows)]
    for color, (key, label) in zip(
        SERIES, (("anchored", "DPS"), ("baseline", "Same-noise baseline"))
    ):
        values = np.asarray(
            [[row["reference"][str(d)][key] for d in distances] for row in rows]
        )
        mean, std = values.mean(0), values.std(0, ddof=1)
        panel.plot(
            distances, 100 * mean, color=color, lw=2, marker="o", ms=4, label=label
        )
        fill_band(panel, distances, 100 * (mean - std), 100 * (mean + std), color)
    label_panel(
        panel,
        "(d) Internal anchors: agreement vs distance",
        "Distance from anchored plane (voxels)",
        "Agreement with reference (%)",
        legend=True,
    )


def plot_coverage(panel, rows, size):
    """Agreement with the reference volume by the number of its planes given."""
    counts = sorted({row["count"] for row in rows})
    for color, (key, label) in zip(
        SERIES, (("whole", "All planes"), ("free_planes", "Unanchored planes only"))
    ):
        groups = [
            [row[key] for row in rows if row["count"] == count and row[key] is not None]
            for count in counts
        ]
        # With every plane anchored, no free plane is left.
        positions = [position for position, group in enumerate(groups) if group]
        means = [100 * np.mean(groups[position]) for position in positions]
        panel.plot(positions, means, color=color, lw=2, marker="o", ms=4, label=label)
    panel.set_xticks(range(len(counts)), [str(count) for count in counts])
    label_panel(
        panel,
        "(e) Controlled recovery",
        f"Nested axis-0 anchor planes (of {size})",
        "Agreement with reference (%)",
        legend=True,
    )


# SR ----------------------------------------------------------------------


def render_sr(root, out):
    results, run, cache = read_results(root, "sr")
    config = load_config(run)
    low = torch.load(cache / "lr.pt", weights_only=True)[0]
    high = torch.load(cache / f"step{results['step']}.pt", weights_only=True)[0]
    render_training(
        results["evaluation"],
        (
            {"LR MSE": [row["lr_mse"] for row in results["evaluation"]]},
            "(b) Mismatch with LR input",
            "Downsampled HR vs LR MSE",
        ),
        read_metrics(run),
        config.train.burn_in_steps,
        1000,
        out / "sr-training.png",
    )
    scale = config.data.scale
    render_sections(
        real_crops(config, config.data.sr_size),
        {
            "LR, nearest": upsample_nearest(low, scale),
            "LR, trilinear": upsample_linear(low, scale),
            "SR": high,
        },
        11.4,
        out / "sr-sections.png",
    )
    render_volume(high, out / "sr-volume.png")


# Both stages -------------------------------------------------------------


def render_volume(volume, path):
    figure = plt.figure(figsize=(8, 7), facecolor="#f8fafc")
    panel = figure.add_subplot(projection="3d")
    draw_volume(panel, volume.numpy(), PHASE_COLORS)
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
    save(figure, path, pad=0.03)


def render_sections(crops, volumes, height, path):
    """Three real crops above the center sections of each named volume."""
    figure, panels = plt.subplots(len(volumes) + 1, 3, figsize=(8.4, height))
    for column, crop in enumerate(crops[:3].argmax(1)):
        show(panels[0, column], crop, f"Real crop {column + 1}")
    for row, (name, volume) in enumerate(volumes.items(), 1):
        for axis, plane in enumerate(PLANES):
            section = volume.select(axis, volume.shape[axis] // 2)
            show(panels[row, axis], section, f"{name} {plane}")
    figure.tight_layout(pad=0.6, h_pad=1.0)
    save(figure, path)


def render_training(evaluation, middle, metrics, burn_in, tick, path):
    """The structure score, a panel of the stage's own (series by label, title,
    ylabel) and the critic logits over the steps, burn-in shaded."""
    steps = [row["step"] for row in evaluation]
    structure = {"Structure": [row["structure"] for row in evaluation]}
    first = (structure, "(a) Structure score", "Mean error / real split error")
    figure, panels = plt.subplots(1, 3, figsize=(12, 3.5))
    for panel, (series, title, ylabel) in zip(panels, (first, middle)):
        for color, (label, values) in zip(SERIES, series.items()):
            panel.plot(steps, values, color=color, lw=2, label=label)
        label_panel(panel, title, "Step", ylabel, legend=len(series) > 1)
    plot_logits(panels[2], metrics)
    label_panel(panels[2], "(c) Mean critic logit", "Step")
    panels[2].set_xlim(0, steps[-1] * 1.22)
    panels[2].set_xticks(range(0, steps[-1] + 1, tick))
    for panel in panels:
        panel.axvspan(0, burn_in, color="#e5e7eb", alpha=0.6, lw=0)
    figure.tight_layout(w_pad=1.5)
    save(figure, path)


def plot_logits(panel, metrics):
    """Mean critic logit of real and generated pairs over the three planes."""
    names = {tag for row in metrics for tag in row if tag.startswith("score/")}
    for color, (kind, label) in zip(SERIES, (("real", "Real"), ("fake", "Generated"))):
        tags = sorted(tag for tag in names if tag.endswith(f"/{kind}"))
        points = [
            (row["step"], np.mean([row[tag] for tag in tags]))
            for row in metrics
            if all(row.get(tag) is not None for tag in tags)
        ]
        steps, values = np.asarray(points).T
        window = min(LOGIT_WINDOW, len(values))
        smooth = np.convolve(values, np.ones(window) / window, mode="valid")
        panel.plot(steps[len(steps) - len(smooth) :], smooth, color=color, lw=2)
        panel.annotate(
            label,
            (steps[-1], smooth[-1]),
            xytext=(4, 0),
            textcoords="offset points",
            color=INK,
            va="center",
            fontsize=9,
        )


# Anode -------------------------------------------------------------------


def render_anode(root, out):
    results, _, cache = read_results(root, "anode")
    data = load_config(resolve_path(results["lr_run"])).data
    probs = torch.load(cache / "lr.pt", weights_only=True)
    high = torch.load(cache / "hr.pt", weights_only=True)[0]
    real = load_volume(real_volume_paths(data)[0]).to(torch.uint8)
    render_anode_profile(results, out / "anode-profile.png")
    render_anode_sections(
        {
            "Real": (real, 1),
            "Real, LR grid": (
                to_lr_grid(real, data.scale, data.num_phases),
                data.scale,
            ),
            "LR": (probs[0].argmax(0), data.scale),
            "SR": (high, 1),
        },
        out / "anode-sections.png",
    )
    render_anode_volumes({"Real": real, "Generated": high}, out / "anode-volume.png")


def render_anode_profile(results, path):
    lr, sr = results["lr"]["profile"], results["sr"]["profile"]
    scale = results["source_pixels_per_lr_voxel"]
    series = (
        ("Real", sr["real"], None, 1, INK),
        ("LR", lr["generated"], lr["generated_std"], scale, SERIES[0]),
        ("SR", sr["generated"], sr["generated_std"], 1, SERIES[1]),
    )
    figure, panels = plt.subplots(1, 3, figsize=(12, 3.4), sharex=True)
    names = ("(a) Pore", "(b) Graphite", "(c) Silicon")
    for phase, (panel, name) in enumerate(zip(panels, names, strict=True)):
        for label, means, stds, spacing, color in series:
            mean = np.asarray(means[phase])
            depth = (np.arange(len(mean)) + 0.5) * spacing
            panel.plot(depth, mean, color=color, lw=1.8, label=label)
            if stds is not None:
                std = np.asarray(stds[phase])
                fill_band(panel, depth, mean - std, mean + std, color)
        first = phase == 0
        ylabel = "Fraction of the xy section" if first else None
        label_panel(panel, name, "Depth z (source pixels)", ylabel, legend=first)
    figure.tight_layout(w_pad=1.5)
    save(figure, path)


def render_anode_sections(volumes, path):
    """xy sections near both faces and the two side planes; volumes maps a name
    to the volume and its source pixels per voxel."""
    figure, panels = plt.subplots(len(volumes), 4, figsize=(11.2, 11.6))
    for row, (name, (volume, spacing)) in zip(panels, volumes.items(), strict=True):
        depth, center = volume.shape[0], volume.shape[1] // 2
        sections = {
            f"xy, z = {z * spacing}": volume[z] for z in (depth // 4, 3 * depth // 4)
        }
        sections |= {"xz": volume[:, center], "yz": volume[:, :, center]}
        for panel, (title, section) in zip(row, sections.items(), strict=True):
            show(panel, section, f"{name}, {title}", ANODE_COLORS)
    figure.tight_layout(pad=0.6, h_pad=1.0)
    save(figure, path)


def render_anode_volumes(volumes, path):
    """Two volumes side by side with depth z drawn upward."""
    figure = plt.figure(figsize=(12, 6), facecolor="#f8fafc")
    for column, (title, volume) in enumerate(volumes.items()):
        panel = figure.add_subplot(1, 2, column + 1, projection="3d")
        panel.set_facecolor(figure.get_facecolor())
        upward = np.ascontiguousarray(volume.numpy().transpose(2, 1, 0))
        draw_volume(panel, upward, ANODE_COLORS)
        figure.text(0.25 + 0.5 * column, 0.97, title, ha="center", color=INK)
    figure.subplots_adjust(left=0, right=1, bottom=0, top=0.95, wspace=0)
    save(figure, path, pad=0.03)


if __name__ == "__main__":
    main()
