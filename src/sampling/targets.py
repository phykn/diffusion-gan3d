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
    """Target phase fractions of each z row: one vector for the whole volume
    (`fractions`) or a depth profile (`profile`, see ProfileSpec)."""

    def __init__(self, num_phases, fractions=None, profile=None):
        if fractions is not None and profile is not None:
            raise ValueError("give fractions or profile, not both.")
        if fractions is not None:
            values = check_fractions(fractions, num_phases, "fractions")
            self.positions = torch.zeros(1, dtype=torch.float64)
            self.values = values[None]
            self.interpolation = "constant"
        else:
            try:
                spec = ProfileSpec.model_validate(profile)
            except ValidationError as error:
                problem = error.errors()[0]
                place = ".".join(map(str, problem["loc"]))
                raise ValueError(f"profile {place}: {problem['msg']}") from None
            positions = torch.tensor([p for p, _ in spec.points], dtype=torch.float64)
            if (positions < 0).any() or (positions > 1).any():
                raise ValueError("profile depths must lie in [0, 1].")
            if (positions.diff() <= 0).any():
                raise ValueError("profile depths must increase.")
            self.positions = positions
            self.values = torch.stack(
                [
                    check_fractions(values, num_phases, "profile fractions")
                    for _, values in spec.points
                ]
            )
            self.interpolation = spec.interpolation

    def rows(self, depths):
        """Target fractions [K, rows] at row depths in [-1, 1]."""
        position = ((depths.double().cpu() + 1) * 0.5).clamp(0, 1)
        index = torch.searchsorted(self.positions, position, right=True) - 1
        lower = index.clamp(0, len(self.positions) - 1)
        values = self.values[lower]
        if self.interpolation == "linear" and len(self.positions) > 1:
            upper = (index + 1).clamp(max=len(self.positions) - 1)
            span = (self.positions[upper] - self.positions[lower]).clamp_min(1e-12)
            weight = ((position - self.positions[lower]) / span).clamp(0, 1)
            values = values + weight[:, None] * (self.values[upper] - values)
        return values.T.float()


def check_fractions(values, num_phases, name):
    values = torch.as_tensor(values, dtype=torch.float64)
    if values.shape != (num_phases,):
        raise ValueError(f"{name} must have {num_phases} entries.")
    if (
        not bool(torch.isfinite(values).all())
        or (values < 0).any()
        or (values > 1).any()
    ):
        raise ValueError(f"{name} must lie in [0, 1].")
    if abs(float(values.sum()) - 1) > SUM_TOLERANCE:
        raise ValueError(f"{name} must sum to 1.")
    return values
