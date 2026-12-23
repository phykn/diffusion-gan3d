import math
from bisect import bisect_right
from pathlib import Path
from threading import Lock

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles

from app.backend.src.response import TORTUOSITY_MAX_VOXELS, volume_response
from app.backend.src.schema import GenerateRequest, PrepareRequest
from src.axes import PORE_PHASE
from src.device import is_out_of_memory

FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend" / "dist"


def create_app(inference, config):
    """The HTTP API of a HighResolutionPipeline within the limits of a
    ServerConfig, and the built frontend when there is one."""
    app = FastAPI(title="Diffusion-GAN 3D inference")
    generate_lock = Lock()
    app.state.generate_lock = generate_lock

    @app.get("/api/health")
    def health():
        try:
            return describe_model(inference, config)
        except ValueError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/prepare")
    def prepare(request: PrepareRequest):
        try:
            request.check_limits(config)
            labels = torch.tensor(request.image, dtype=torch.long)
            return {"image": inference.prepare_image(labels).tolist()}
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/generate", response_class=Response)
    def generate(request: GenerateRequest):
        if not generate_lock.acquire(blocking=False):
            raise HTTPException(
                status_code=503,
                detail="generation is busy; retry later",
                headers={"Retry-After": "1"},
            )
        try:
            request.check_limits(config)
            labels = generate_volume(inference, request, config)
            return volume_response(labels, inference.device, request.tortuosity)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except (MemoryError, RuntimeError) as exc:
            if not is_out_of_memory(exc):
                raise
            raise HTTPException(
                status_code=413, detail=f"generation exceeds available memory: {exc}"
            ) from exc
        finally:
            generate_lock.release()

    if FRONTEND_DIR.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
    return app


def describe_model(inference, config):
    lr = inference.lr
    return {
        "device": str(inference.device),
        # One LR block in source pixels: the anchor crop.
        "crop_size": lr.sr_size,
        "lr_size": lr.lr_size,
        "pixels_per_voxel": lr.pixels_per_voxel,
        "overlap": lr.settings.overlap,
        "guidance": lr.settings.guidance,
        "num_phases": inference.num_phases,
        "depth_extent": inference.depth_extent,
        "pore_phase": PORE_PHASE,
        "max_axis_blocks": max_axis_blocks(inference, config),
        "tortuosity_max_voxels": TORTUOSITY_MAX_VOXELS,
    }


def max_axis_blocks(inference, config):
    """The most blocks along one axis that keep it within max_size."""

    def axis_size(count):
        return max(inference.estimate_memory(blocks=(1, 1, count)).shape)

    counts = range(2, config.max_blocks + 1)
    return 1 + bisect_right(counts, config.max_size, key=axis_size)


def generate_volume(inference, request, config):
    geometry = {"blocks": request.blocks, "shape": request.shape}
    targets = request.targets()
    estimate = inference.estimate_memory(**geometry, **targets)
    if (
        max(estimate.shape) > config.max_size
        or math.prod(estimate.shape) > config.max_voxels
    ):
        raise ValueError(
            f"output shape {list(estimate.shape)} exceeds the server limits of "
            f"{config.max_size} voxels per axis and {config.max_voxels} voxels"
        )
    if estimate.tile_count > config.max_tiles:
        raise ValueError(
            f"{estimate.tile_count} LR tiles exceed the server limit of "
            f"{config.max_tiles}"
        )
    inference.check_memory(estimate)
    return inference.generate(
        **geometry,
        **targets,
        seed=request.seed,
        depth_origin=request.depth_origin,
        depth_extent=request.depth_extent,
    )
