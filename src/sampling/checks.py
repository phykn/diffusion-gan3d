"""Checks of the values that callers pass to the generation API."""

import math
from collections.abc import Sequence


def parse_shape(value, name):
    """An integer or three of them as (z, y, x)."""
    if isinstance(value, int) and not isinstance(value, bool):
        shape = (value, value, value)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        shape = tuple(value)
    else:
        raise TypeError(f"{name} must be an integer or three integers.")
    if len(shape) != 3 or any(
        not isinstance(size, int) or isinstance(size, bool) or size < 1
        for size in shape
    ):
        raise ValueError(f"{name} must contain exactly three positive integers.")
    return shape


def check_non_negative(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
    return value


def is_finite_number(value):
    """Whether value is a finite int or float; a bool is not a number here."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )
