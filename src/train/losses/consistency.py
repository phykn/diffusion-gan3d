from src.config.schema import CONSISTENCY_TOLERANCE
from src.data.resize import downsample


def consistency_loss(high, low):
    """SR output downsampled to the LR grid must match the clean LR fractions;
    errors below the tolerance are free, so fine boundaries can still move.
    Returns the loss and the error itself."""
    error = (downsample(high, low.shape[2:]) - low).square().mean()
    return (error - CONSISTENCY_TOLERANCE).clamp_min(0), error
