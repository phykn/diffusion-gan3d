import pytest
import torch

from src.model.critic import PairCritic2D
from src.train.critics import critic_losses
from src.train.losses.gan import relativistic_loss
from src.train.sections import Pairs


def _penalty(scores, inputs):
    """R1 or R2 as defined, for autograd to differentiate."""
    penalties = []
    for score in scores:
        (gradient,) = torch.autograd.grad(score.sum(), inputs, create_graph=True)
        penalties.append(gradient.square().flatten(1).sum(1).mean())
    return torch.stack(penalties).mean()


@pytest.mark.parametrize(
    ("depth_channels", "transition", "gamma", "score_scale"),
    # The last one saturates the loss: many pairs have no gradient at all.
    [(0, 0, 0.5, 1), (0, 7, 0.0, 1), (4, 0, 0.5, 1), (4, 7, 0.5, 1), (4, 7, 0.5, 1e4)],
)
def test_critic_update_matches_the_double_backward(
    depth_channels, transition, gamma, score_scale
):
    torch.manual_seed(0)
    critic = PairCritic2D(
        num_phases=2,
        channels=(4, 6),
        embedding_channels=8,
        depth_channels=depth_channels,
        gradient_checkpointing=True,
        pyramid_min_size=4,
    ).double()
    with torch.no_grad():
        # Also the layers that start at zero.
        for parameter in critic.parameters():
            parameter.add_(0.2 * torch.randn_like(parameter))
        critic.output.weight.mul_(score_scale)

    def pairs(count, size=17):
        sections = torch.randn(2, count, 2, size, size).double()
        depth = torch.randn(count, depth_channels, size).double()
        return Pairs(*sections, depth if depth_channels else None)

    real, fake = pairs(3), pairs(5)
    losses = critic_losses(critic, real, fake, transition, gamma)
    gradients = torch.autograd.grad(losses.total, critic.parameters())

    real.previous.requires_grad_(True)
    fake.previous.requires_grad_(True)
    real_scores = critic(*real, transition)
    fake_scores = critic(*fake, transition)
    adversarial = relativistic_loss(real_scores, fake_scores)
    r1 = _penalty(real_scores, real.previous)
    r2 = _penalty(fake_scores, fake.previous)
    total = adversarial + 0.5 * gamma * (r1 + r2)
    expected = torch.autograd.grad(total, critic.parameters())

    torch.testing.assert_close(
        (losses.total, losses.adversarial, losses.r1, losses.r2),
        (total, adversarial, r1, r2),
    )
    torch.testing.assert_close(gradients, expected, rtol=1e-9, atol=1e-12)
