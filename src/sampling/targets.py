"""Target phase fractions of each z row: for the whole volume or over depth."""

from typing import Annotated, Literal

import torch
from pydantic import BaseModel, ConfigDict, Field, ValidationError

SUM_TOLERANCE = 1e-6
Number = Annotated[float, Field(strict=True)]


class ProfileSpec(BaseModel):
    """Phase fractions over depth: points (depth, fractions) with depth 0 at
    the coating surface and 1 at the substrate, joined linearly or held
    constant up to the next point."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    interpolation: Literal["linear", "constant"] = "linear"
    points: tuple[tuple[Number, tuple[Number, ...]], ...] = Field(min_length=1)


class FractionTarget:
    """One fraction vector for the whole volume (`fractions`) or a depth
    profile (`profile`, see ProfileSpec)."""

    def __init__(self, num_phases, fractions=None, profile=None):
        if fractions is not None and profile is not None:
            raise ValueError("give fractions or profile, not both.")
        if fractions is not None:
            values = _check_fractions(fractions, num_phases, "fractions")
            self.positions = torch.zeros(1, dtype=torch.float64)
            self.values = values[None]
            self.is_linear = False
            return
        spec = _parse_profile(profile)
        self.positions = torch.tensor([p for p, _ in spec.points], dtype=torch.float64)
        if (self.positions < 0).any() or (self.positions > 1).any():
            raise ValueError("profile depths must lie in [0, 1].")
        if (self.positions.diff() <= 0).any():
            raise ValueError("profile depths must increase.")
        self.values = torch.stack(
            [
                _check_fractions(values, num_phases, "profile fractions")
                for _, values in spec.points
            ]
        )
        self.is_linear = spec.interpolation == "linear"

    def rows(self, depths):
        """Target fractions [K, rows] at row depths [rows] in [-1, 1]."""
        position = ((depths.double().cpu() + 1) * 0.5).clamp(0, 1)
        last = len(self.positions) - 1
        index = torch.searchsorted(self.positions, position, right=True) - 1
        lower, upper = index.clamp(0, last), (index + 1).clamp(max=last)
        values = self.values[lower]
        if self.is_linear:
            span = (self.positions[upper] - self.positions[lower]).clamp_min(1e-12)
            weight = ((position - self.positions[lower]) / span).clamp(0, 1)
            values = values + weight[:, None] * (self.values[upper] - values)
        return values.T.float()


def _parse_profile(profile):
    try:
        return ProfileSpec.model_validate(profile)
    except ValidationError as error:
        problem = error.errors()[0]
        place = ".".join(map(str, problem["loc"]))
        raise ValueError(f"profile {place}: {problem['msg']}") from None


def _check_fractions(values, num_phases, name):
    values = torch.as_tensor(values, dtype=torch.float64)
    if values.shape != (num_phases,):
        raise ValueError(f"{name} must have {num_phases} entries.")
    # NaN fails this comparison too.
    if not bool(((values >= 0) & (values <= 1)).all()):
        raise ValueError(f"{name} must lie in [0, 1].")
    if abs(float(values.sum()) - 1) > SUM_TOLERANCE:
        raise ValueError(f"{name} must sum to 1.")
    return values
