import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from paper.scripts.common import (
    SAMPLES,
    SMOKE_SAMPLES,
    cache_dir,
    cached,
    connectivity,
    depth_origins,
    describe_crops,
    describe_volumes,
    make_reference,
    mean_std,
    parse_args,
    read_evaluation,
    real_crops,
    run_generators,
    wall_minutes,
    write_results,
)
from src.api import SuperResolutionAPI
from src.config.io import shorten_path
from src.data.resize import downsample_labels
from src.stats.volume import lr_mse

DESCRIPTION = (
    "Evaluate one run's SR stage for the paper: HR structure, baselines and LR "
    "agreement. Writes sr-results.json to --out and caches the LR inputs and HR "
    "volumes in its cache/; --reuse recomputes the metrics from them "
    "without sampling."
)
# Second SR seed per LR input, to separate what SR adds from what LR fixes.
RESEED = 1000


def main(argv=None):
    evaluate(parse_args(DESCRIPTION, "SR run directory.", argv))


def evaluate(args):
    run = args.run
    samples = SMOKE_SAMPLES if args.smoke else SAMPLES
    api = SuperResolutionAPI(run, args.device)
    config = api.config
    final, weights = run_generators(run, "sr")
    cache = cache_dir(args.out, run, args.smoke)
    reference = make_reference(real_crops(config, config.data.sr_size))
    # The LR inputs come from the LR model inside the SR export.
    low = cached(
        cache / "lr.pt",
        args.reuse,
        lambda: [
            api.lr.generate_probs(seed=seed, depth_origin=origin)
            for seed, origin in enumerate(depth_origins(config)[:samples])
        ],
    )

    results = {
        "run": shorten_path(run),
        "lr_run": config.source.lr_run,
        "step": final,
        "training_minutes": wall_minutes(run),
        "real": real_summary(reference),
        "evaluation": read_evaluation(run),
        "steps": {},
    }
    for step, export in sorted(weights.items()):
        volumes = cached(
            cache / f"step{step}.pt",
            args.reuse,
            lambda: refine_samples(export, args.device, low),
        )
        print(f"step {step}: {len(volumes)} volumes")
        results["steps"][str(step)] = describe_step(
            volumes, low, reference, full=step == final
        )
        if step == final:
            high = volumes
    nearest = [upsample_nearest(volume, api.scale) for volume in low]
    linear = [upsample_linear(volume, api.scale) for volume in low]
    results["baselines"] = {
        "nearest": describe_step(nearest, low, reference, full=True),
        "linear": describe_step(linear, low, reference, full=False),
    }
    again = cached(
        cache / f"step{final}-reseed.pt",
        args.reuse,
        lambda: refine_samples(weights[final], args.device, low, RESEED),
    )
    results["reseed"] = {
        "between_seeds": changed_voxels(high, again),
        "from_nearest": changed_voxels(high, nearest),
    }
    write_results(args.out / "sr-results.json", results)


def real_summary(reference):
    return describe_crops(reference) | {
        "size": reference.sections.shape[-1],
        # Separate regions of each phase per section pixel.
        "cluster_density": reference.statistics.clusters[0].tolist(),
    }


def refine_samples(export, device, volumes, offset=0):
    model = SuperResolutionAPI(export, device)
    origins = depth_origins(model.config)
    return [
        model.refine(volume, seed=offset + index, depth_origin=origins[index])
        for index, volume in enumerate(volumes)
    ]


def upsample_nearest(low, scale):
    labels = low.argmax(0).to(torch.uint8)
    for dim in range(labels.ndim):
        labels = labels.repeat_interleave(scale, dim)
    return labels


def upsample_linear(low, scale):
    probs = F.interpolate(low[None], scale_factor=scale, mode="trilinear")
    return probs[0].argmax(0).to(torch.uint8)


def describe_step(volumes, low, reference, full):
    summary, cluster_density = describe_volumes(volumes, reference)
    pairs = list(zip(volumes, low, strict=True))
    summary |= {
        "cluster_density": cluster_density,
        "lr_mse": mean_std([lr_mse(high, source) for high, source in pairs]),
        "lr_agreement": mean_std(
            [lr_agreement(high, source) for high, source in pairs]
        ),
    }
    return summary | connectivity(volumes) if full else summary


def lr_agreement(high, low):
    """Fraction of LR voxels whose majority HR phase is the LR label."""
    coarse = downsample_labels(high, len(low), low.shape[1:])
    return float((coarse.argmax(0) == low.argmax(0)).float().mean())


def changed_voxels(first, second):
    return mean_std(
        [(a != b).float().mean() for a, b in zip(first, second, strict=True)]
    )


if __name__ == "__main__":
    main()
