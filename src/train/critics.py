"""The plane critics: one per plane, their scores and their losses."""

from torch import nn

from src.axes import PLANES
from src.data.depth import depth_channels
from src.model.critic import PairCritic2D
from src.train.losses.gan import critic_objective, relativistic_loss
from src.train.sections import Pairs


def build_critics(config):
    """One pair critic per plane; side planes also read the row depths."""
    critic = config.model.critic
    channels = depth_channels(config.model.generator.depth_frequencies)
    return nn.ModuleDict(
        {
            plane: PairCritic2D(
                num_phases=config.data.num_phases,
                channels=critic.channels,
                embedding_channels=config.model.generator.embedding_channels,
                depth_channels=0 if plane == "xy" else channels,
                gradient_checkpointing=config.model.gradient_checkpointing,
                pyramid_min_size=critic.pyramid_min_size,
            )
            for plane in PLANES
            if plane in config.data.images
        }
    )


def score_pairs(critic, pairs, time):
    return critic(pairs.previous, pairs.current, time, pairs.depth)


def critic_losses(critic, real, fake, time, gamma):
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
    real_score = score_pairs(critic, real, time)
    fake_score = score_pairs(critic, fake, time)
    losses = critic_objective(
        relativistic_loss(real_score, fake_score),
        real_score,
        fake_score,
        (real.previous,),
        (fake.previous,),
        gamma,
    )
    return losses, real_score, fake_score
