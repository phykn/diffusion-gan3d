from src.data.resize import downsample


def consistency_loss(high, low, tolerance):
    """SR output downsampled to the LR grid must match the clean LR fractions;
    errors below tolerance are free, so fine boundaries can still move."""
    reconstructed = downsample(high, tuple(low.shape[2:]))
    error = (reconstructed - low).square().mean()
    return (error - tolerance).clamp_min(0), error
