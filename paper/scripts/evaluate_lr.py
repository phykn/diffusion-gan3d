import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from paper.scripts import anchors
from paper.scripts.common import (
    cache_dir,
    describe_crops,
    make_reference,
    parse_args,
    read_evaluation,
    real_crops,
    training_image,
    wall_minutes,
    write_results,
)
from src.api import LowResolutionAPI
from src.config.io import shorten_path

DESCRIPTION = (
    "Evaluate the micrograph's LR run for the paper: the scores logged in training "
    "and the plane conditioning. Writes lr-results.json to --out and caches the "
    "generated volumes in its cache/; --reuse recomputes the metrics from them "
    "without sampling."
)


def main(argv=None):
    evaluate(parse_args(DESCRIPTION, "LR run directory.", argv))


def evaluate(args):
    api = LowResolutionAPI(args.run, args.device)
    config = api.config
    results = {
        "run": shorten_path(args.run),
        "step": int(api.payload["step"]),
        "training_minutes": wall_minutes(args.run),
        "real": describe_crops(make_reference(real_crops(config, config.data.lr_size))),
        "evaluation": read_evaluation(args.run),
        "anchor": anchors.anchor_experiments(
            api,
            training_image(config),
            anchors.SMOKE if args.smoke else anchors.FULL,
            cache_dir(args.out, args.run, args.smoke),
            args.reuse,
        ),
    }
    write_results(args.out / "lr-results.json", results)


if __name__ == "__main__":
    main()
