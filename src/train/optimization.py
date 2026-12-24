"""Optimizer steps with finite checks, and the EMA of the generator."""

import torch
from torch.nn.utils import parameters_to_vector

from src.device import wide_dtype


def check_loss(loss, name):
    if not bool(torch.isfinite(loss.detach())):
        raise FloatingPointError(f"non-finite {name} loss; optimizer was not stepped.")


def step_optimizer(optimizer, scaler, name):
    """Step unless the gradient is not finite (an error without AMP); returns
    whether it stepped and the gradient metrics."""
    scaler.unscale_(optimizer)
    gradients = [p.grad for group in optimizer.param_groups for p in group["params"]]
    gradient = parameters_to_vector(gradients)
    norm = torch.linalg.vector_norm(gradient, dtype=wide_dtype(gradient.device))
    finite = bool(torch.isfinite(norm))
    if not finite and not scaler.is_enabled():
        raise FloatingPointError(
            f"non-finite {name} gradient; optimizer was not stepped."
        )
    scaler.step(optimizer)
    return finite, {
        f"gradient/{name}": norm if finite else None,
        f"skipped/{name}": int(not finite),
    }


@torch.no_grad()
def update_ema(ema, model, decay):
    for average, parameter in zip(ema.parameters(), model.parameters(), strict=True):
        average.lerp_(parameter, 1.0 - decay)
