"""The plane critics: one per plane, their scores and their losses."""

import torch
from torch import nn

from src.axes import PLANES
from src.config.schema import DEPTH_FREQUENCIES, EMBEDDING_CHANNELS, PYRAMID_MIN_SIZE
from src.data.depth import depth_channels
from src.model.critic import PairCritic2D
from src.train.losses.gan import critic_objective, relativistic_loss
from src.train.sections import Pairs


def build_critics(config):
    """One pair critic per plane; side planes are conditioned on the row depths."""
    critic = config.model.critic
    channels = depth_channels(DEPTH_FREQUENCIES)
    return nn.ModuleDict(
        {
            plane: PairCritic2D(
                num_phases=config.data.num_phases,
                channels=critic.channels,
                embedding_channels=EMBEDDING_CHANNELS,
                depth_channels=0 if plane == "xy" else channels,
                gradient_checkpointing=config.model.gradient_checkpointing,
                pyramid_min_size=PYRAMID_MIN_SIZE,
            )
            for plane in PLANES
            if plane in config.data.images
        }
    )


def score_pairs(critic, pairs, transition):
    """Scores of the pairs at one transition; real and fake counts may differ."""
    time = torch.full((len(pairs.previous),), transition, device=pairs.previous.device)
    return critic(pairs.previous, pairs.current, time, pairs.depth)


def critic_losses(critic, real, fake, transition, gamma):
    """Adversarial and R1/R2 losses of one plane, with the real and fake scores."""
    # Detached copies keep the shared pairs gradient-free for the generator.
    real = Pairs(
        real.previous.detach().requires_grad_(True),
        real.current.detach(),
        real.depth,
    )
    fake = Pairs(
        fake.previous.detach().float().requires_grad_(True),
        fake.current.detach().float(),
        fake.depth,
    )
    real_score = score_pairs(critic, real, transition)
    fake_score = score_pairs(critic, fake, transition)
    losses = critic_objective(
        relativistic_loss(real_score, fake_score),
        real_score,
        fake_score,
        (real.previous,),
        (fake.previous,),
        gamma,
    )
    return losses, real_score, fake_score
