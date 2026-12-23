import torch
import torch.nn.functional as F


def relativistic_loss(preferred, other):
    """RpGAN loss: each other sample should score below its paired preferred one.

    Pairs remove the logistic loss's mode-dropping optima; the smaller batch is
    reused to pair every sample.
    """
    losses = []
    for first, second in zip(preferred, other, strict=True):
        index = torch.arange(max(len(first), len(second)), device=first.device)
        margin = second[index % len(second)] - first[index % len(first)]
        losses.append(F.softplus(margin).mean())
    return torch.stack(losses).mean()


def gradient_penalty(scores, inputs):
    """Mean over the score sizes of the squared input-gradient norm per sample."""
    penalties = []
    for logits in scores:
        (grad,) = torch.autograd.grad(logits.sum(), inputs, create_graph=True)
        penalties.append(grad.square().flatten(1).sum(1).mean())
    return torch.stack(penalties).mean()
