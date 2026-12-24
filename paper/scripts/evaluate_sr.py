import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from paper.scripts.common import (
    SAMPLES,
    SMOKE_SAMPLES,
    by_axis,
    cache_dir,
    cached,
    depth_origins,
    describe_crops,
    describe_volumes,
    make_reference,
    parse_args,
    pore_tortuosity,
    read_evaluation,
    real_crops,
    wall_minutes,
    write_results,
)
from src.api import SuperResolutionAPI
from src.config.io import shorten_path

DESCRIPTION = (
    "Evaluate the micrograph's SR run for the paper: sections and pore tortuosity of "
    "the refined volumes, and the sections of plainly enlarged LR volumes. Writes "
    "sr-results.json to --out and caches the LR inputs and SR volumes in its cache/; "
    "--reuse recomputes the metrics from them without sampling."
)


def main(argv=None):
    evaluate(parse_args(DESCRIPTION, "SR run directory.", argv))


def evaluate(args):
    api = SuperResolutionAPI(args.run, args.device)
    config = api.config
    cache = cache_dir(args.out, args.run, args.smoke)
    reference = make_reference(real_crops(config, config.data.sr_size))
    origins = depth_origins(config)[: SMOKE_SAMPLES if args.smoke else SAMPLES]
    # The LR inputs come from the LR model inside the SR export.
    low = cached(
        cache / "lr.pt",
        args.reuse,
        lambda: [
            api.lr.generate_probs(seed=seed, depth_origin=origin)
            for seed, origin in enumerate(origins)
        ],
    )
    high = cached(
        cache / "hr.pt",
        args.reuse,
        lambda: [
            api.refine(volume, seed=seed, depth_origin=origin)
            for seed, (volume, origin) in enumerate(zip(low, origins, strict=True))
        ],
    )
    print(f"SR: {len(high)} volumes of {tuple(high[0].shape)}")
    results = {
        "run": shorten_path(args.run),
        "lr_run": config.source.lr_run,
        "step": int(api.payload["step"]),
        "training_minutes": wall_minutes(args.run),
        "real": describe_crops(reference),
        "evaluation": read_evaluation(args.run),
        "sr": describe_volumes(high, reference)
        | {"tortuosity_phase0": by_axis([pore_tortuosity(volume) for volume in high])},
        "baselines": {
            name: describe_volumes([enlarge(v, api.scale) for v in low], reference)
            for name, enlarge in (
                ("nearest", upsample_nearest),
                ("linear", upsample_linear),
            )
        },
    }
    write_results(args.out / "sr-results.json", results)


def upsample_nearest(low, scale):
    labels = low.argmax(0).to(torch.uint8)
    for dim in range(labels.ndim):
        labels = labels.repeat_interleave(scale, dim)
    return labels


def upsample_linear(low, scale):
    probs = F.interpolate(low[None], scale_factor=scale, mode="trilinear")
    return probs[0].argmax(0).to(torch.uint8)


if __name__ == "__main__":
    main()
