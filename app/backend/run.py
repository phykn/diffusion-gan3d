import argparse
import sys
from pathlib import Path

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.backend.src.app import create_app
from app.backend.src.config import DEFAULT_CONFIG, load_server_config
from app.backend.src.pipeline import HighResolutionPipeline
from src.cli import add_device_argument


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run the 3D inference API.")
    parser.add_argument(
        "--weight",
        type=Path,
        required=True,
        help="SR generator.pt or its run directory",
    )
    parser.add_argument(
        "--lr-weight",
        type=Path,
        help="LR generator.pt or run directory (default: the LR stored in the SR export)",
    )
    add_device_argument(parser)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Request and output limits (default: config/web.yaml).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Default: 127.0.0.1.")
    parser.add_argument("--port", type=int, default=8000, help="Default: 8000.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    config = load_server_config(args.config)
    pipeline = HighResolutionPipeline(args.weight, args.lr_weight, args.device)
    uvicorn.run(create_app(pipeline, config), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
