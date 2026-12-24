"""The plane critics: one per plane, and their losses."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.autograd.graph import get_gradient_edge
from torch.nn.utils import parameters_to_vector

from src.axes import PLANES
from src.config.schema import EMBEDDING_CHANNELS, PYRAMID_MIN_SIZE
from src.data.depth import DEPTH_CHANNELS
from src.model.critic import NEGATIVE_SLOPE, Layers, PairCritic2D
from src.train.losses.gan import relativistic_loss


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


class FirstPass(Layers):
    """Keeps the inputs of the activations and the places of the convolutions'
    outputs in the graph (the outputs themselves would take memory)."""

    def __init__(self):
        self.inputs, self.outputs = [], []

    def activate(self, x):
        self.inputs.append(x.detach())
        return super().activate(x)

    def convolve(self, convolution, x, shift=None):
        out = super().convolve(convolution, x, shift)
        self.outputs.append(get_gradient_edge(out))
        return out


class SecondPass(FirstPass):
    """Runs the activations with the slopes of a first pass, using up its inputs.
    Convolutions pass their output on detached, so each one's graph ends there."""

    def __init__(self, first):
        super().__init__()
        self.inputs = first.inputs

    def activate(self, x):
        return torch.ops.aten.leaky_relu_backward(
            x, self.inputs.pop(0), NEGATIVE_SLOPE, False
        )

    def convolve(self, convolution, x, shift=None):
        return super().convolve(convolution, x, shift).detach()


def critic_losses(critic, real, fake, transition, gamma):
    """The RpGAN loss of one plane critic plus R1 (reals) and R2 (fakes) of one
    weight gamma, every update (R3GAN). real and fake are Pairs.

    R1 and R2 square the gradients v = dS/dx_t of the scores S. PyTorch would
    differentiate v by convolutions with kernels as large as the section. But S is
    piecewise linear in x_t: with a and w the derivatives of the loss in S and v,
    its parameter gradient is that of a S(x_t + w/a), the slopes of the activations
    held. So a second pass gives it, and the gradients in the outputs of that
    pass's convolutions are those of the first.
    """
    # Detached copies keep the shared pairs gradient-free for the generator.
    previous = torch.cat((real.previous, fake.previous.to(real.previous))).detach()
    current = torch.cat((real.current, fake.current.to(real.current))).detach()
    depth = None if real.depth is None else torch.cat((real.depth, fake.depth))

    def score(x, layers):
        """The scores [sizes, B] with an x_t of its own for every size."""
        pairs = [
            critic.build_pyramid(torch.cat((x_t, current), 1))[level]
            for level, x_t in enumerate(x)
        ]
        return torch.stack(critic.score(pairs, depth, transition, layers))

    sizes = len(critic.build_pyramid(previous))
    x = torch.stack([previous] * sizes).requires_grad_(True)
    first = FirstPass()
    scores = score(x, first)
    split = len(real.previous), len(fake.previous)
    real_scores, fake_scores = scores.split(split, 1)
    adversarial = relativistic_loss(real_scores, fake_scores)
    # Too little to change a, but keeps a flat loss from making it 0: a divides v.
    nudge = 1e-20 * (fake_scores.sum() - real_scores.sum())
    v, a, *output_gradients = torch.autograd.grad(
        adversarial + nudge, (x, scores, *first.outputs)
    )
    divisor = a[..., None, None, None]
    v = (v / divisor).requires_grad_(True)
    r1, r2 = (part.square().flatten(2).sum(2).mean() for part in v.split(split, 1))
    total = adversarial.detach() + 0.5 * gamma * (r1 + r2)
    (w,) = torch.autograd.grad(total, v)

    second = SecondPass(first)
    outputs = score(x.detach() + w / divisor, second), *second.outputs
    parameters = list(critic.parameters())
    gradients = torch.autograd.grad(outputs, parameters, (a, *output_gradients))
    # A term of value 0 that has these gradients.
    weights = parameters_to_vector(parameters)
    term = (weights - weights.detach()) @ parameters_to_vector(gradients)
    return CriticLosses(
        total=total.detach() + term,
        adversarial=adversarial.detach(),
        r1=r1.detach(),
        r2=r2.detach(),
        real_score=real_scores[0].detach().mean(),
        fake_score=fake_scores[0].detach().mean(),
    )
