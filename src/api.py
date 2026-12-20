"""Volume generation: LR from noise (with anchors and target fractions by DPS),
then SR from LR to the source resolution."""

import math
from dataclasses import dataclass
from functools import cached_property

import torch

from src.config.io import load_generation_settings
from src.data.phases import encode_phases
from src.data.resize import resize_phases
from src.device import check_device, default_device
from src.export import (
    build_diffusion,
    check_lr_source,
    export_config,
    load_denoiser,
    read_export,
)
from src.sampling.guidance import FractionTarget, Guidance, PlaneAnchor
from src.sampling.inputs import DepthPlacement, TileInputs
from src.sampling.memory import check_memory, estimate_memory
from src.sampling.plan import (
    check_non_negative,
    choose_sr_margin,
    make_plan,
    parse_shape,
)
from src.sampling.sampler import Predictor, TileSampler

__all__ = ["LowResolutionAPI", "PlaneAnchor", "SuperResolutionAPI"]


def output_shape(blocks, shape, patch, overlap):
    if blocks is not None and shape is not None:
        raise ValueError("give only one of blocks and shape.")
    if blocks is not None:
        counts = parse_shape(blocks, "blocks")
        if not 2 * overlap < patch:
            raise ValueError(f"blocks need 0 <= 2 * overlap < patch ({patch}).")
        result = tuple(patch + (n - 1) * (patch - 2 * overlap) for n in counts)
    elif shape is not None:
        result = parse_shape(shape, "shape")
    else:
        result = (patch,) * 3
    if any(value < patch for value in result):
        raise ValueError(f"every output axis must be at least the patch ({patch}).")
    return result


@dataclass(frozen=True)
class SamplingRequest:
    sampler: TileSampler
    plan: object
    channels: int
    probabilities: bool
    guided: bool = False
    # The SR coarse input adds a volume to the denoiser input.
    volume_input: bool = False
    extra_host_bytes: int = 0

    @cached_property
    def estimate(self):
        predictor = self.sampler.predictor
        return estimate_memory(
            self.plan,
            predictor.num_phases,
            self.channels,
            predictor.device,
            probabilities=self.probabilities,
            guided=self.guided,
            volume_input=self.volume_input,
            extra_host_bytes=self.extra_host_bytes,
        )

    def sample(self, storage, **options):
        storage = check_memory(self.estimate, self.sampler.predictor.device, storage)
        return self.sampler.sample(
            self.plan, storage=storage, probabilities=self.probabilities, **options
        )


def load_predictor(weights, stage, device):
    payload = read_export(weights, stage)
    config = export_config(payload)
    model = load_denoiser(payload, config).to(device)
    diffusion = build_diffusion(config).to(device)
    return payload, config, Predictor(model, diffusion, config, device)


class LowResolutionAPI:
    """LR volumes from noise. Sizes and anchor coordinates are LR voxels; depth
    origin and extent are source pixels of the side images."""

    def __init__(self, weights, device=None):
        self.device = check_device(default_device() if device is None else device)
        _, self.config, self.predictor = load_predictor(weights, "lr", self.device)
        data = self.config.data
        self.sr_size = data.sr_size
        self.lr_size = data.lr_size
        self.pixels_per_voxel = self.config.pixels_per_voxel
        self.num_phases = data.num_phases
        self.margin = self.predictor.model.downsample_factor
        self.settings = load_generation_settings()

    def prepare_image(self, image):
        """Source-resolution labels [H, W] as LR phase fractions for an
        anchor; H and W must be whole multiples of the LR voxel size."""
        scale = round(self.pixels_per_voxel)
        if image.ndim != 2 or any(size % scale for size in image.shape):
            raise ValueError(
                f"an anchor image must be 2D labels with sides that are multiples "
                f"of {scale} source pixels (one LR voxel)."
            )
        probs = encode_phases(image[None], self.num_phases)
        probs = resize_phases(probs, tuple(size // scale for size in image.shape))[0]
        # Area resizing can round a full cell to 1 + eps; anchors require [0, 1].
        return probs.clamp_(0.0, 1.0)

    def plan(self, *, blocks=None, shape=None, overlap=None):
        overlap = check_non_negative(
            self.settings.overlap if overlap is None else overlap, "overlap"
        )
        patch = self.lr_size
        return make_plan(
            output_shape(blocks, shape, patch, overlap), patch, self.margin, overlap
        )

    def estimate_memory(
        self,
        *,
        blocks=None,
        shape=None,
        overlap=None,
        anchors=(),
        fractions=None,
        profile=None,
        guidance=None,
        probabilities=False,
    ):
        plan = self.plan(blocks=blocks, shape=shape, overlap=overlap)
        guided = self._guidance(guidance) > 0 and bool(
            tuple(anchors) or fractions is not None or profile is not None
        )
        return self._request(plan, guided, probabilities).estimate

    def _guidance(self, guidance):
        return self.settings.guidance if guidance is None else guidance

    def _request(self, plan, guided, probabilities):
        return SamplingRequest(
            TileSampler(self.predictor),
            plan,
            self.config.model.generator.channels[0],
            probabilities,
            guided=guided,
        )

    def check_memory(self, estimate, storage="auto"):
        return check_memory(estimate, self.device, storage)

    def generate(self, anchors=(), **options):
        """Labels uint8 (D, H, W) on the CPU.

        anchors: PlaneAnchor sections to follow. fractions: target phase
        fractions of the whole volume; profile: target fractions over depth
        (src/sampling/guidance.py ProfileSpec). guidance: their DPS strength
        (config/gen.yaml when None; 0 turns it off).
        """
        return self._generate(anchors, probabilities=False, **options)

    def generate_probs(self, anchors=(), **options):
        """Phase fractions float32 (C, D, H, W) on the CPU; options as generate."""
        return self._generate(anchors, probabilities=True, **options)

    def _generate(
        self,
        anchors=(),
        *,
        probabilities,
        blocks=None,
        shape=None,
        fractions=None,
        profile=None,
        seed=None,
        guidance=None,
        overlap=None,
        storage="auto",
        progress=False,
        depth_origin=0.0,
        depth_extent=None,
    ):
        plan = self.plan(blocks=blocks, shape=shape, overlap=overlap)
        depth = DepthPlacement(self.config, depth_origin, depth_extent)
        target = None
        if fractions is not None or profile is not None:
            target = FractionTarget(self.num_phases, fractions, profile)
        guide = Guidance(
            plan,
            self.num_phases,
            self._guidance(guidance),
            self.device,
            self.predictor.diffusion,
            anchors=tuple(anchors),
            target=target,
            depth=depth,
        )
        request = self._request(plan, guide.is_active, probabilities)
        return request.sample(
            storage,
            seed=seed,
            inputs=TileInputs(self.config, plan, self.device, depth),
            guide=guide if guide.is_active else None,
            progress=progress,
        )


def lr_fractions(low, num_phases):
    """LR labels (D, H, W) or fractions (C, D, H, W) as float32 fractions."""
    if not isinstance(low, torch.Tensor):
        raise TypeError("low must be a tensor.")
    if low.dtype.is_floating_point:
        if low.ndim != 4 or low.shape[0] != num_phases:
            raise ValueError(f"LR fractions must have shape ({num_phases}, D, H, W).")
        low = low.detach().to("cpu", torch.float32)
        if not bool(torch.isfinite(low).all() & (low >= 0).all() & (low <= 1).all()):
            raise ValueError("LR fractions must be finite and in [0, 1].")
        return low
    if low.ndim != 3:
        raise ValueError("LR labels must have shape (D, H, W).")
    return encode_phases(low.detach().cpu()[None], num_phases)[0]


class SuperResolutionAPI:
    """Source-resolution volumes from LR ones; the SR export carries the LR
    model it refines. tile_size and overlap are HR voxels; tiles default to
    the training size."""

    def __init__(self, weights, device=None, lr_weights=None):
        self.device = check_device(default_device() if device is None else device)
        payload, self.config, self.predictor = load_predictor(
            weights, "sr", self.device
        )
        data = self.config.data
        self.sr_size = data.sr_size
        self.lr_size = data.lr_size
        self.scale = data.scale
        self.num_phases = data.num_phases
        self.margin = choose_sr_margin(self.scale)
        self.lr = LowResolutionAPI(
            payload["lr"] if lr_weights is None else lr_weights, self.device
        )
        check_lr_source(self.lr.config, self.config)

    def default_tiling(self, tile_size=None):
        """HR tile edge (default: the training size) and its overlap, aligned to
        the scale and at most 8."""
        scale = self.scale
        tile_size = self.sr_size if tile_size is None else tile_size
        if type(tile_size) is not int or tile_size < scale or tile_size % scale:
            raise ValueError(f"tile_size must be a positive multiple of {scale}.")
        return tile_size, min(8 // scale, (tile_size - 1) // (2 * scale)) * scale

    def plan(self, low_shape, *, tile_size=None, overlap=None):
        scale = self.scale
        shape = tuple(n * scale for n in parse_shape(low_shape, "low shape"))
        tile_size, default_overlap = self.default_tiling(tile_size)
        overlap = check_non_negative(
            default_overlap if overlap is None else overlap, "overlap"
        )
        if 2 * overlap % scale:
            raise ValueError(f"2 * overlap must be a multiple of the scale ({scale}).")
        return make_plan(shape, tile_size, self.margin, overlap)

    def estimate_memory(
        self, low_shape, *, tile_size=None, overlap=None, probabilities=False
    ):
        plan = self.plan(low_shape, tile_size=tile_size, overlap=overlap)
        return self._request(plan, probabilities).estimate

    def _request(self, plan, probabilities):
        scale = self.scale
        low = math.prod(n // scale for n in plan.output_shape)
        padded = math.prod(n // scale for n in plan.region_shape)
        return SamplingRequest(
            TileSampler(self.predictor),
            plan,
            self.config.model.generator.channels[0],
            probabilities,
            volume_input=True,
            # The LR fractions and their padded copy stay in RAM.
            extra_host_bytes=4 * self.num_phases * (low + padded),
        )

    def check_memory(self, estimate, storage="auto"):
        return check_memory(estimate, self.device, storage)

    def refine(self, low, **options):
        """HR labels uint8 (D, H, W) * scale on the CPU."""
        return self._refine(low, probabilities=False, **options)

    def refine_probs(self, low, **options):
        """HR phase fractions float32 (C, D, H, W) * scale; options as refine."""
        return self._refine(low, probabilities=True, **options)

    def _refine(
        self,
        low,
        *,
        probabilities,
        seed=None,
        tile_size=None,
        overlap=None,
        storage="auto",
        progress=False,
        depth_origin=0.0,
        depth_extent=None,
    ):
        probs = lr_fractions(low, self.num_phases)
        plan = self.plan(probs.shape[1:], tile_size=tile_size, overlap=overlap)
        depth = DepthPlacement(self.config, depth_origin, depth_extent)
        inputs = TileInputs(self.config, plan, self.device, depth, low=probs)
        return self._request(plan, probabilities).sample(
            storage, seed=seed, inputs=inputs, progress=progress
        )
