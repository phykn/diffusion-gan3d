import math
from dataclasses import dataclass

from src.config.schema import (
    ADAM_BETA1,
    BETA2_END,
    BETA2_START,
    BURN_IN_LR_SCALE,
    BURN_IN_PENALTY_SCALE,
)


@dataclass(frozen=True)
class BurnInValues:
    lr: float
    betas: tuple[float, float]
    penalty_scale: float
    ema_decay: float


def burn_in_values(config, step):
    """Cosine-move lr, Adam beta2, gradient penalty scale and EMA half-life from start to
    end over train.burn_in_steps (Huang et al., The GAN is dead; long live the GAN!,
    2024, Appendix D): early large steps need a low beta2, and a slower critic
    later lets the generator keep the structure.
    """
    optim, steps = config.optim, config.train.burn_in_steps
    progress = 0.5 - 0.5 * math.cos(math.pi * min(step / steps, 1.0)) if steps else 1.0

    def move(start, end):
        return start + (end - start) * progress

    # A half-life growing from zero keeps the random init out of the EMA.
    half_life = (
        progress * math.log(0.5) / math.log(optim.ema_decay)
        if optim.ema_decay > 0
        else 0.0
    )
    return BurnInValues(
        lr=optim.lr * move(1.0, BURN_IN_LR_SCALE),
        betas=(ADAM_BETA1, move(BETA2_START, BETA2_END)),
        penalty_scale=move(1.0, BURN_IN_PENALTY_SCALE),
        ema_decay=0.5 ** (1.0 / half_life) if half_life > 0 else 0.0,
    )
