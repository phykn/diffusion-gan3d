"""Command-line flags and number types that several programs share."""

import argparse

from src.device import default_device


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("value must be positive")
    return number


def non_negative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return number


def positive_float(value):
    number = float(value)
    if not 0.0 < number < float("inf"):
        raise argparse.ArgumentTypeError("value must be finite and positive")
    return number


def non_negative_float(value):
    number = float(value)
    if not 0.0 <= number < float("inf"):
        raise argparse.ArgumentTypeError("value must be finite and non-negative")
    return number


def add_device_argument(parser):
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "mps"),
        default=default_device(),
        help="Compute device; CUDA, then Apple MPS, then CPU when available.",
    )
