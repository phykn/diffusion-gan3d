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
