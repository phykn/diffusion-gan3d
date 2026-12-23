"""Volume generation: LR from noise (with anchors and target fractions by DPS),
then SR from LR to the source resolution."""

import torch

from src.config.io import load_generation_settings
from src.data.phases import encode_phases
from src.data.resize import resize_phases
from src.device import check_device, default_device
from src.export import check_lr_source, export_config, load_denoiser, read_export
from src.sampling.anchors import PlaneAnchor
from src.sampling.checks import check_non_negative, parse_shape
from src.sampling.guidance import Guidance
from src.sampling.inputs import DepthPlacement, TileInputs
from src.sampling.memory import check_memory, estimate_memory
from src.sampling.plan import choose_margin, make_plan
from src.sampling.sampler import Predictor, TileSampler
from src.sampling.targets import FractionTarget

__all__ = ["LowResolutionAPI", "PlaneAnchor", "SuperResolutionAPI"]


class _StageAPI:
    """One stage's export on a device."""

    stage = None

    def __init__(self, weights, device=None):
        self.device = check_device(default_device() if device is None else device)
        self.payload = read_export(weights, self.stage)
        self.config = export_config(self.payload)
        self.sr_size = self.config.data.sr_size
        self.lr_size = self.config.data.lr_size
        self.num_phases = self.config.data.num_phases
        self.margin = choose_margin(self.config)
        model = load_denoiser(self.payload, self.config).to(self.device)
        self.predictor = Predictor(model, self.config, self.device)

    def check_memory(self, estimate, storage="auto"):
        """Where the state goes, "cpu" or "cuda"; MemoryError when it does not fit."""
        return check_memory(estimate, self.device, storage)

    def _sample(
        self, plan, inputs, *, probabilities, storage, progress, seed, guide=None
    ):
        estimate = estimate_memory(
            self.config,
            plan,
            self.device,
            probabilities=probabilities,
            guided=guide is not None,
        )
        return TileSampler(
            self.predictor,
            plan,
            inputs,
            seed=seed,
            guide=guide,
            probabilities=probabilities,
            storage=self.check_memory(estimate, storage),
        ).run(progress)


class LowResolutionAPI(_StageAPI):
    """LR volumes from noise. Sizes and anchor coordinates are LR voxels; depth
    origin and extent are source pixels of the side images."""

    stage = "lr"

    def __init__(self, weights, device=None):
        super().__init__(weights, device)
        self.pixels_per_voxel = self.config.pixels_per_voxel
        self.settings = load_generation_settings()

    def prepare_image(self, image):
        """Source-resolution labels [H, W] as LR phase fractions for an
        anchor; H and W must be whole multiples of the LR voxel size."""
        scale = self.config.data.scale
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
        """The tiles of an output of `shape`, or of `blocks` training patches
        per axis; one patch when neither is given."""
        patch = self.lr_size
        overlap = check_non_negative(
            self.settings.overlap if overlap is None else overlap, "overlap"
        )
        if blocks is not None and shape is not None:
            raise ValueError("give only one of blocks and shape.")
        if blocks is not None:
            counts = parse_shape(blocks, "blocks")
            if not 2 * overlap < patch:
                raise ValueError(f"blocks need 0 <= 2 * overlap < patch ({patch}).")
            shape = tuple(patch + (n - 1) * (patch - 2 * overlap) for n in counts)
        shape = parse_shape(patch if shape is None else shape, "shape")
        if any(size < patch for size in shape):
            raise ValueError(f"every output axis must be at least the patch ({patch}).")
        return make_plan(shape, patch, self.margin, overlap)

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
        has_target = bool(anchors) or fractions is not None or profile is not None
        return estimate_memory(
            self.config,
            plan,
            self.device,
            probabilities=probabilities,
            guided=has_target and self._strength(guidance) > 0,
        )

    def generate(self, anchors=(), **options):
        """Labels uint8 (D, H, W) on the CPU.

        anchors: PlaneAnchor sections to follow. fractions: target phase
        fractions of the whole volume; profile: target fractions over depth
        (src/sampling/targets.py ProfileSpec). guidance: their DPS strength
        (config/generation.yaml when None; 0 turns it off).
        """
        return self._generate(anchors, probabilities=False, **options)

    def generate_probs(self, anchors=(), **options):
        """Phase fractions float32 (C, D, H, W) on the CPU; options as generate."""
        return self._generate(anchors, probabilities=True, **options)

    def _generate(
        self,
        anchors,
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
            self._strength(guidance),
            self.device,
            self.predictor.diffusion,
            anchors=anchors,
            target=target,
            depth=depth,
        )
        return self._sample(
            plan,
            TileInputs(self.config, plan, self.device, depth),
            probabilities=probabilities,
            storage=storage,
            progress=progress,
            seed=seed,
            guide=guide if guide.is_active else None,
        )

    def _strength(self, guidance):
        return self.settings.guidance if guidance is None else guidance


class SuperResolutionAPI(_StageAPI):
    """Source-resolution volumes from LR ones; the SR export carries the LR
    model it refines. tile_size and overlap are HR voxels; tiles default to
    the training size."""

    stage = "sr"

    def __init__(self, weights, device=None, lr_weights=None):
        super().__init__(weights, device)
        self.scale = self.config.data.scale
        self.lr = LowResolutionAPI(
            self.payload["lr"] if lr_weights is None else lr_weights, self.device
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
        """The HR tiles that refine an LR volume of low_shape."""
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
        return estimate_memory(
            self.config, plan, self.device, probabilities=probabilities
        )

    def refine(self, low, **options):
        """HR labels uint8 (D, H, W) * scale on the CPU, from LR labels
        (D, H, W) or fractions (C, D, H, W)."""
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
        low = lr_fractions(low, self.num_phases)
        plan = self.plan(low.shape[1:], tile_size=tile_size, overlap=overlap)
        depth = DepthPlacement(self.config, depth_origin, depth_extent)
        return self._sample(
            plan,
            TileInputs(self.config, plan, self.device, depth, low),
            probabilities=probabilities,
            storage=storage,
            progress=progress,
            seed=seed,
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
