import argparse
import dataclasses
import sys
from itertools import zip_longest
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.check.common import (
    add_guidance_argument,
    add_run_arguments,
    add_view_argument,
    depth_options,
    load_api,
    save_results,
    write_json,
)
from scripts.check.figures import black_to_white, show_labels, view_volumes
from src.api import PlaneAnchor
from src.axes import PLANES
from src.cli import non_negative_int
from src.console import field, metric, path_field, section, status
from src.data.images import read_labels
from src.stats.anchor import (
    measure_boundaries,
    measure_distance_divergence,
    measure_slice_smoothness,
)

STRIP_DISTANCES = (0, 1, 2, 4, 8, 16, 32, 64)
STRIP_COLUMNS = 5


@dataclasses.dataclass(frozen=True)
class AnchorPlanes:
    """The anchors of one check, the volume slices they set and the labels
    [N, H, W] that those slices should get."""

    anchors: list
    indices: list
    labels: torch.Tensor
    # The file and crop of a real image.
    source: dict | None = None


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Guide an LR sample with anchor planes: sections of a "
        "generated reference, or one boundary plane from a real image."
    )
    parser.add_argument(
        "--plane",
        choices=PLANES,
        default="xy",
        help="Anchor plane (default: xy).",
    )
    parser.add_argument(
        "--count",
        type=non_negative_int,
        default=3,
        help="Evenly spread planes of a generated reference (default: 3).",
    )
    parser.add_argument(
        "--anchor",
        type=Path,
        help="Real 2D label PNG; its center crop anchors one boundary plane "
        "instead of --count reference planes.",
    )
    parser.add_argument(
        "--side",
        choices=("start", "end"),
        help="Boundary plane of --anchor (default: start).",
    )
    add_guidance_argument(parser)
    add_run_arguments(parser, "lr")
    add_view_argument(parser)
    args = parser.parse_args(argv)
    args.axis = PLANES.index(args.plane)
    if args.side is not None and args.anchor is None:
        parser.error("--side needs --anchor.")
    if args.anchor is not None:
        args.side = args.side or "start"
    check_anchors(args, parser)


def check_anchors(args, parser):
    section("Anchor check")
    api = load_api(args, __file__, "lr")
    if args.anchor is None:
        planes = reference_planes(args, api, parser)
    else:
        planes = real_plane(args, api)
    if planes.indices:
        field("Guidance", f"{args.guidance:.2f}")
    options = {"seed": args.seed + 1, **depth_options(args)}
    status("Generating anchored sample")
    anchored = api.generate(planes.anchors, guidance=args.guidance, **options)
    # The same noise without anchors shows what the anchors changed.
    baseline = api.generate(**options)
    save_results(anchored, args, api.num_phases)
    report = report_anchors(args, planes, anchored, baseline)
    path_field("Report", write_json(args.out / "anchor.json", report))
    if args.anchor is not None:
        path = args.out / "volume_continuation.png"
        save_strip(anchored, planes.labels[0], args, api.num_phases, path)
        path_field("Figure", path)
    if args.view:
        view_volumes(unanchored=baseline, anchored=anchored)


def reference_planes(args, api, parser):
    """Evenly spread sections of a generated reference volume."""
    patch = api.lr_size
    count = args.count if args.guidance > 0 else 0
    if count > patch:
        parser.error(f"--count must be at most {patch}.")
    status("Generating reference")
    reference = api.generate(seed=args.seed, **depth_options(args))
    sections = reference.movedim(args.axis, 0)
    indices = [(2 * index + 1) * patch // (2 * count) for index in range(count)]
    anchors = [
        PlaneAnchor(sections[index], plane=args.plane, at=index) for index in indices
    ]
    field("Anchors", f"{count} {args.plane} planes")
    return AnchorPlanes(anchors, indices, sections[indices])


def real_plane(args, api):
    """The center crop of a real image on a boundary plane."""
    labels = read_labels(args.anchor)
    height, width = labels.shape
    size, patch = api.sr_size, api.lr_size
    if height < size or width < size:
        raise ValueError(f"anchor image must contain a {size} x {size} crop.")
    top, left = (height - size) // 2, (width - size) // 2
    crop = torch.from_numpy(labels[top : top + size, left : left + size].copy())
    image = api.prepare_image(crop.long())
    # A real xz/yz image puts the volume at the depth of its crop, in a
    # coating as thick as the image, unless the flags say otherwise.
    if args.axis != 0:
        if args.depth_origin is None:
            args.depth_origin = float(top)
        if args.depth_extent is None:
            args.depth_extent = float(height)
    path, region = args.anchor.resolve(), (top, left, size, size)
    index = 0 if args.side == "start" else patch - 1
    field("Anchor", f"{path}, crop {region} -> input {patch} x {patch}")
    field("Boundary", f"{args.plane}, {args.side} plane {index}")
    return AnchorPlanes(
        [PlaneAnchor(image, plane=args.plane, at=index)],
        [index],
        image.argmax(0)[None],
        source={"path": str(path), "crop": list(region)},
    )


def report_anchors(args, planes, anchored, baseline):
    """Print how the anchors were met and what they changed; returns the report."""
    indices = planes.indices
    match = None
    if indices:
        actual = anchored.movedim(args.axis, 0)[indices]
        match = float((actual == planes.labels).double().mean())
    profile = measure_distance_divergence(anchored, baseline, indices, args.axis)
    smoothness = measure_slice_smoothness(anchored, indices, args.axis, baseline)
    report = {
        "plane": args.plane,
        "indices": indices,
        "guidance": args.guidance,
        "anchor": planes.source,
        "side": args.side,
        "anchor_match": match,
        "smoothness": dataclasses.asdict(smoothness),
        "divergence": profile,
    }
    section("Quality")
    metric("Anchor match", format_percent(match))
    if args.anchor is not None:
        boundary = measure_boundaries(anchored, indices, args.axis)
        report["boundary"] = dataclasses.asdict(boundary)
        metric(
            "First change",
            f"{format_percent(boundary.anchor_change)} vs ordinary "
            f"{format_percent(boundary.ordinary_change)} "
            f"({format_ratio(boundary.change_ratio)})",
        )
    peak = ""
    if indices:
        peak = f" at distance {smoothness.peak_anchor_distance}"
    metric(
        "Smoothness",
        f"p95 {format_ratio(smoothness.p95_ratio)}, "
        f"peak {format_ratio(smoothness.max_ratio)}{peak}",
    )
    metric(
        "Surface bumps",
        f"{smoothness.reversal_rate:.2%} vs baseline "
        f"{format_percent(smoothness.baseline_reversal_rate)} "
        f"({format_ratio(smoothness.reversal_ratio)})",
    )
    if indices:
        near = "anchor" if args.anchor is None else "boundary"
        metric("Anchor effect", f"{near} {format_profile(profile)}")
    return report


def format_profile(profile):
    """The change at the anchors, its mean and the change farthest from them."""
    known = [(d, value) for d, value in enumerate(profile) if value is not None]
    mean = sum(value for _, value in known) / len(known)
    distance, farthest = known[-1]
    return (
        f"{format_percent(known[0][1])}, mean {format_percent(mean)}, "
        f"farthest {format_percent(farthest)} at distance {distance}"
    )


def format_percent(value):
    return "n/a" if value is None else f"{value:.2%}"


def format_ratio(value):
    return "n/a" if value is None else f"{value:.2f}x"


def save_strip(volume, anchor, args, num_phases, path):
    """The anchor image and the generated slices at growing distances from it."""
    slices = volume.movedim(args.axis, 0)
    if args.side == "end":
        slices = slices.flip(0)
    last = len(slices) - 1
    index = 0 if args.side == "start" else last
    place = f"{args.plane}, index {index}"
    images = [
        (f"Condition input (target)\n{place}", anchor),
        (f"Generated output\n{place}", slices[0]),
    ]
    distances = [distance for distance in STRIP_DISTANCES[1:] if distance < last]
    for distance in (*distances, last):
        images.append((f"Generated d={distance}", slices[distance]))
    rows = -(-len(images) // STRIP_COLUMNS)
    figure, panels = plt.subplots(
        rows, STRIP_COLUMNS, squeeze=False, figsize=(12, 2.5 * rows)
    )
    for panel, image in zip_longest(panels.flat, images):
        if image is None:
            panel.axis("off")
        else:
            show_labels(
                panel, image[1], num_phases, image[0], black_to_white(num_phases)
            )
    panels[0, 0].add_patch(
        Rectangle(
            (-0.5, -0.5),
            anchor.shape[1],
            anchor.shape[0],
            fill=False,
            edgecolor="#F97316",
            linewidth=3.0,
        )
    )
    figure.suptitle(f"One-sided continuation from the {args.side} plane")
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
