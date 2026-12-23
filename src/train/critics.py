"""The plane critics: one per plane, and their losses."""

from dataclasses import dataclass

import torch
from torch import nn

from src.axes import PLANES
from src.config.schema import EMBEDDING_CHANNELS, PYRAMID_MIN_SIZE
from src.data.depth import DEPTH_CHANNELS
from src.model.critic import PairCritic2D
from src.train.losses.gan import gradient_penalty, relativistic_loss


@dataclass(frozen=True)
class CriticLosses:
    total: torch.Tensor
    # Detached, for the metrics; the scores are means at the full size.
    adversarial: torch.Tensor
    r1: torch.Tensor
    r2: torch.Tensor
    real_score: torch.Tensor
    fake_score: torch.Tensor


def build_critics(config):
    """One pair critic per plane; side planes are conditioned on the row depths."""
    return nn.ModuleDict(
        {
            plane: PairCritic2D(
                num_phases=config.data.num_phases,
                channels=config.model.critic.channels,
                embedding_channels=EMBEDDING_CHANNELS,
                depth_channels=0 if plane == "xy" else DEPTH_CHANNELS,
                gradient_checkpointing=config.model.gradient_checkpointing,
                pyramid_min_size=PYRAMID_MIN_SIZE,
            )
            for plane in PLANES
            if plane in config.data.images
        }
    )


def critic_losses(critic, real, fake, transition, gamma):
    """The RpGAN loss of one plane critic plus R1 (reals) and R2 (fakes) of one
    weight gamma, every update (R3GAN). real and fake are Pairs."""
    # Detached copies keep the shared pairs gradient-free for the generator.
    real_previous = real.previous.detach().requires_grad_(True)
    fake_previous = fake.previous.detach().float().requires_grad_(True)
    fake_current = fake.current.detach().float()
    real_scores = critic(real_previous, real.current, real.depth, transition)
    fake_scores = critic(fake_previous, fake_current, fake.depth, transition)
    adversarial = relativistic_loss(real_scores, fake_scores)
    r1 = gradient_penalty(real_scores, real_previous)
    r2 = gradient_penalty(fake_scores, fake_previous)
    return CriticLosses(
        total=adversarial + 0.5 * gamma * (r1 + r2),
        adversarial=adversarial.detach(),
        r1=r1.detach(),
        r2=r2.detach(),
        real_score=real_scores[0].detach().mean(),
        fake_score=fake_scores[0].detach().mean(),
    )
