import logging
import math

import torch
from fastapi.responses import Response

from src.axes import AXES, PORE_PHASE
from src.stats.volume import tortuosity

logger = logging.getLogger(__name__)

# taufactor takes seconds per axis at 256^3 on a CPU; larger volumes skip it.
TORTUOSITY_MAX_VOXELS = 256**3


def volume_response(volume, device, tortuosity):
    shape = ",".join(str(axis) for axis in volume.shape)
    headers = {"X-Volume-Shape": shape}
    if tortuosity:
        headers["X-Tortuosity"] = tortuosity_header(volume, device)
    return Response(
        volume.numpy().tobytes(),
        media_type="application/octet-stream",
        headers=headers,
    )


def tortuosity_header(volume, device):
    """Pore tortuosity along z, y and x ("inf" without a path), or "skipped"."""
    if math.prod(volume.shape) > TORTUOSITY_MAX_VOXELS:
        return "skipped"
    values = (pore_tortuosity(volume, axis, device) for axis in AXES)
    return ",".join("unavailable" if tau is None else f"{tau:.8g}" for tau in values)


def pore_tortuosity(volume, axis, device):
    try:
        return tortuosity(volume, phase=PORE_PHASE, axis=axis, device=device)
    except (RuntimeError, ValueError, ZeroDivisionError) as exc:
        # Memory exhaustion is a request failure, not a missing metric; MPS
        # reports it as a plain RuntimeError.
        if isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc):
            raise
        logger.warning("pore tortuosity unavailable: %s", exc)
        return None
