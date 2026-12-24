import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import to_rgba_array
from matplotlib.patches import FancyArrowPatch
from PIL import Image, ImageDraw
from scipy import stats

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
    MUTED,
    PHASE_COLORS,
    SERIES,
    STYLE,
    draw_volume,
    fill_band,
    label_panel,
    save,
    show,
)
from paper.scripts.evaluate_simulated import real_volume_paths
from paper.scripts.evaluate_sr import upsample_linear, upsample_nearest
from src.axes import AXES, AXIS_NAMES, PLANES
from src.config.io import resolve_path
from src.storage import load_volume

ROI_COLOR = "#F97316"
# (left, top) of the example crops drawn on the training image, beside the
# external anchor crop.
ROI_POSITIONS = ((18, 16), (536, 24))
# Moving-average window of the critic logits, in logged steps.
LOGIT_WINDOW = 200
# Degrees of freedom of the 95% intervals: the fewest that four volumes on each
# side allow, so the intervals are conservative.
HELDOUT_FREEDOM = 3
PANEL_LETTERS = "abcdefgh"
POINT_STYLE = {"fmt": "o", "ms": 6, "capsize": 3}
ANODE_PHASES = ("Pore", "Graphite", "Silicon")
PHASE_NAMES = {
    "anode": ANODE_PHASES,
    "particles": ("Pore", "Small spheres", "Long ellipsoids"),
}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Render the paper figures from the evaluate_*.py results "
        "and their caches."
    )
    parser.add_argument(
        "--results",
        type=Path,
        required=True,
        help="Folder with the *-results.json files and their cache/.",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="Folder for the PNG figures."
    )
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(STYLE)
    render_lr(args.results, args.out)
    render_sr(args.results, args.out)
    names = [
        name
        for path in sorted(args.results.glob("*-results.json"))
        if (name := path.name.removesuffix("-results.json")) not in ("lr", "sr")
    ]
    for name in names:
        render_simulated(args.results, name, args.out)
    render_overview(args.results, names[0], args.out / "overview.png")
    heldout = [name for name in names if heldout_path(args.results, name).is_file()]
    if heldout:
        render_tortuosity(args.results, heldout, args.out / "tortuosity.png")


def read_results(root, stage):
    """A stage's results, its run and the folder of its cached volumes."""
    results = json.loads((root / f"{stage}-results.json").read_text(encoding="utf-8"))
    run = resolve_path(results["run"])
    return results, run, cache_dir(root, run)


# LR ----------------------------------------------------------------------


def render_lr(root, out):
    results, run, cache = read_results(root, "lr")
    config = load_config(run)
    external = torch.load(cache / "anchor-external.pt", weights_only=True)
    render_training_image(config, external["crop"], out / "01-training-data.png")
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
        5000,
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
    row = next(r for r in external["rows"] if r["seed"] == 0)
    index, anchored = row["index"], row["anchored"]
    sections = [
        ("(a) Supplied section", external["plane"]),
        ("(b) Imposed, d = 0", anchored[index]),
        ("(c) No condition", row["baseline"][index]),
    ]
    for distance in (2, 8, 24):
        # Small volumes leave out the far sections.
        if index + distance < len(anchored):
            sections.append((f"Imposed, d = {distance}", anchored[index + distance]))
    for panel, (title, section) in zip(panels, sections):
        show(panel, section, title)
    for panel in panels[len(sections) :]:
        panel.remove()


def plot_agreement(panel, rows):
    """Agreement with the reference volume by distance from an internal anchor."""
    distances = [d for d in DISTANCES if all(str(d) in r["reference"] for r in rows)]
    for color, (key, label) in zip(
        SERIES, (("anchored", "One plane imposed"), ("baseline", "No condition"))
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
        "(d) Agreement by distance",
        "Distance from the imposed plane (voxels)",
        "Agreement with known volume (%)",
        legend=True,
    )


def plot_coverage(panel, rows, size):
    """Agreement with the reference volume by the number of its planes given."""
    counts = sorted({row["count"] for row in rows})
    for color, (key, label) in zip(
        SERIES, (("whole", "All planes"), ("free_planes", "Planes not imposed"))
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
        "(e) Agreement by number of planes",
        f"Imposed xy planes (of {size})",
        "Agreement with known volume (%)",
        legend=True,
    )


# SR ----------------------------------------------------------------------


def render_sr(root, out):
    results, run, cache = read_results(root, "sr")
    config = load_config(run)
    low = torch.load(cache / "lr.pt", weights_only=True)[0]
    high = torch.load(cache / "hr.pt", weights_only=True)[0]
    render_training(
        results["evaluation"],
        (
            {"LR MSE": [row["lr_mse"] for row in results["evaluation"]]},
            "(b) Mismatch with LR input",
            "Downsampled HR vs LR MSE",
        ),
        read_metrics(run),
        config.train.burn_in_steps,
        2500,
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
    label_panel(panels[2], "(c) Mean critic logit", "Step", legend=True)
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
        panel.plot(
            steps[len(steps) - len(smooth) :], smooth, color=color, lw=2, label=label
        )


# Simulated samples ---------------------------------------------------------


def render_simulated(root, name, out):
    results, _, cache = read_results(root, name)
    data = load_config(resolve_path(results["lr_run"])).data
    probs = torch.load(cache / "lr.pt", weights_only=True)
    high = torch.load(cache / "hr.pt", weights_only=True)[0]
    real = load_volume(real_volume_paths(data)[0]).to(torch.uint8)
    render_profile(
        results, PHASE_NAMES.get(name, ANODE_PHASES), out / f"{name}-profile.png"
    )
    render_simulated_sections(
        {
            "Real": (real, 1),
            "LR": (probs[0].argmax(0), data.scale),
            "SR": (high, 1),
        },
        out / f"{name}-sections.png",
    )
    render_simulated_volumes(
        {"Real": real, "Generated": high}, out / f"{name}-volume.png"
    )


def render_profile(results, phases, path):
    lr, sr = results["lr"]["profile"], results["sr"]["profile"]
    scale = results["source_pixels_per_lr_voxel"]
    series = (
        ("Real", sr["real"], None, 1, INK),
        ("LR", lr["generated"], lr["generated_std"], scale, SERIES[0]),
        ("SR", sr["generated"], sr["generated_std"], 1, SERIES[1]),
    )
    figure, panels = plt.subplots(1, 3, figsize=(12, 3.4), sharex=True)
    names = [f"({letter}) {phase}" for letter, phase in zip("abc", phases)]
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


def render_simulated_sections(volumes, path):
    """xy sections near both faces and the two side planes; volumes maps a name
    to the volume and its source pixels per voxel."""
    figure, panels = plt.subplots(len(volumes), 4, figsize=(11.2, 8.8))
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


def render_simulated_volumes(volumes, path):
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


def render_overview(root, name, path):
    """What is given (sections) and what each stage makes of it."""
    results, _, cache = read_results(root, name)
    data = load_config(resolve_path(results["lr_run"])).data
    low = torch.load(cache / "lr.pt", weights_only=True)[0].argmax(0).numpy()
    high = torch.load(cache / "hr.pt", weights_only=True)[0].numpy()
    real = load_volume(real_volume_paths(data)[0]).numpy()
    figure = plt.figure(figsize=(12, 4.3))
    center = real.shape[0] // 2
    for row, (axis, plane) in enumerate(zip(AXES, PLANES, strict=True)):
        panel = figure.add_axes((0.02, 0.62 - 0.3 * row, 0.17, 0.25))
        show(panel, real.take(center, axis), None, ANODE_COLORS)
        panel.text(-0.08, 0.5, plane, transform=panel.transAxes, ha="right", color=INK)
    for left, volume in ((0.27, low), (0.66, high)):
        panel = figure.add_axes((left, 0.0, 0.34, 0.92), projection="3d")
        panel.patch.set_alpha(0)
        draw_volume(panel, volume.transpose(2, 1, 0), ANODE_COLORS)
    for x, title in (
        (0.105, "2D label sections"),
        (0.44, f"LR volume, {len(low)}³"),
        (0.83, f"SR volume, {len(high)}³"),
    ):
        figure.text(x, 0.94, title, ha="center", fontsize=12, color=INK)
    for start, end, label in (
        (0.205, 0.285, "stage 1"),
        (0.6, 0.68, "stage 2"),
    ):
        figure.add_artist(
            FancyArrowPatch(
                (start, 0.45),
                (end, 0.45),
                transform=figure.transFigure,
                arrowstyle="-|>",
                mutation_scale=16,
                color=MUTED,
            )
        )
        figure.text((start + end) / 2, 0.48, label, ha="center", color=MUTED)
    save(figure, path)


def heldout_path(root, name):
    return root / f"{name}-heldout.json"


def render_tortuosity(root, names, path):
    """Pore tortuosity along each axis of the generated and real volumes, and
    the generated error against the volumes held out of training."""
    figure, panels = plt.subplots(
        1, len(names) + 1, figsize=(4 * len(names) + 4, 3.7), squeeze=False
    )
    *value_panels, error_panel = panels[0]
    errors = {}
    for number, (panel, name) in enumerate(zip(value_panels, names, strict=True)):
        results = read_results(root, name)[0]
        heldout = json.loads(heldout_path(root, name).read_text(encoding="utf-8"))
        errors[name] = heldout["tortuosity_error"]
        first = number == 0
        plot_tortuosity(panel, results["sr"]["tortuosity_phase0"], heldout["heldout"])
        ylabel = "Pore tortuosity factor" if first else None
        title = f"({PANEL_LETTERS[number]}) {name}"
        label_panel(panel, title, "Axis", ylabel, legend=first)
    plot_errors(error_panel, errors)
    title = f"({PANEL_LETTERS[len(names)]}) Error against held-out"
    label_panel(error_panel, title, "Axis", "Error (%)", legend=True)
    figure.tight_layout(w_pad=1.5)
    save(figure, path)


def plot_tortuosity(panel, generated, heldout):
    """Every real volume, the generated mean and the porosity-only estimate."""
    ticks = np.arange(len(AXIS_NAMES))
    held = [heldout[f"tortuosity_{axis}"] for axis in AXIS_NAMES]
    training = [generated[axis]["real_values"] for axis in AXIS_NAMES]
    for shift, label, values, color in (
        (-0.22, "Held-out", held, INK),
        (0, "Training", training, "#9ca3af"),
    ):
        positions = np.repeat(ticks + shift, [len(points) for points in values])
        points = np.concatenate(values)
        panel.plot(positions, points, "o", ms=5, mfc="none", color=color, label=label)
    summaries = [generated[axis]["generated"] for axis in AXIS_NAMES]
    panel.errorbar(
        ticks + 0.22,
        [summary["mean"] for summary in summaries],
        [summary["std"] for summary in summaries],
        color=SERIES[0],
        label="Generated",
        **POINT_STYLE,
    )
    bruggeman = np.mean(heldout["fraction_0"]) ** -0.5
    panel.axhline(bruggeman, color=MUTED, lw=1, ls="--", label="Bruggeman")
    panel.set_xticks(ticks, AXIS_NAMES)


def plot_errors(panel, errors):
    """The error of each sample with its 95% confidence interval."""
    ticks = np.arange(len(AXIS_NAMES))
    reach = stats.t.ppf(0.975, HELDOUT_FREEDOM)
    for number, (name, by_axis) in enumerate(errors.items()):
        offset = (number - (len(errors) - 1) / 2) * 0.24
        rows = [by_axis[axis]["sr"] for axis in AXIS_NAMES]
        panel.errorbar(
            ticks + offset,
            [row["error_percent"] for row in rows],
            [reach * row["error_sem"] for row in rows],
            color=SERIES[number],
            label=name,
            **POINT_STYLE,
        )
    panel.axhspan(-5, 5, color="#e5e7eb", alpha=0.6, lw=0)
    panel.axhline(0, color=MUTED, lw=1)
    panel.set_ylim(-8, 8)
    panel.set_xticks(ticks, AXIS_NAMES)


if __name__ == "__main__":
    main()
