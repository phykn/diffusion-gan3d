from dataclasses import dataclass

import torch
from tqdm import trange

from src.config.schema import (
    CONSISTENCY_TOLERANCE,
    CORRUPTION_PROBABILITY,
    CORRUPTION_STRENGTH,
)
from src.data.augment import flip_volumes
from src.data.crops import CropSampler
from src.data.resize import resize_phases
from src.export import (
    build_diffusion,
    check_export,
    check_lr_source,
    export_config,
    export_payload,
    load_denoiser,
)
from src.rng import rand, randint, randn
from src.sampling.inputs import DepthPlacement, TileInputs
from src.sampling.memory import check_memory, estimate_memory
from src.sampling.plan import make_plan
from src.sampling.sampler import Predictor, TileSampler
from src.train.core import StepInputs, Trainer
from src.train.losses.consistency import consistency_loss


def corrupt_coarse(low, probability, strength, generator):
    """Gaussian noise on LR fractions (noise conditioning augmentation, Ho et
    al. 2022): with `probability`, x = 2 low - 1 becomes sqrt(1 - s^2) x + s e
    with s uniform in [0, strength]. Returns the fractions and s per volume."""
    count = len(low)
    device = low.device
    active = rand((count,), generator, device) < probability
    level = rand((count,), generator, device) * strength * active
    s = level.view(-1, 1, 1, 1, 1)
    noise = randn(low.shape, generator, device)
    signal = low.mul(2).sub(1)
    corrupted = (1 - s.square()).sqrt() * signal + s * noise
    return corrupted.add(1).mul(0.5), level


@dataclass
class Bank:
    """Frozen LR volumes and the depth of their top rows in real side images."""

    volumes: torch.Tensor  # [N, K, l, l, l] LR fractions on the CPU
    depth_origins: torch.Tensor  # [N] source pixels
    depth_extents: torch.Tensor  # [N] source pixels
    next_index: int = 0

    def state_dict(self):
        return {
            "volumes": self.volumes,
            "depth_origins": self.depth_origins,
            "depth_extents": self.depth_extents,
            "next_index": self.next_index,
        }

    @classmethod
    def from_state(cls, state):
        return cls(
            volumes=state["volumes"],
            depth_origins=state["depth_origins"],
            depth_extents=state["depth_extents"],
            next_index=int(state["next_index"]),
        )


class SRTrainer(Trainer):
    """SR refines volumes of the frozen LR model, kept in a bank that travels in
    the checkpoint; each takes its depth from a real side crop."""

    def __init__(self, config, device, planes, lr, bank=None):
        super().__init__(config, device, planes)
        self.lr_export = check_export(lr, "lr")
        self.lr_config = export_config(self.lr_export)
        check_lr_source(self.lr_config, config)
        data = config.data
        self.side_samplers = {
            axis: CropSampler(
                planes[plane], data.sr_size, data.lr_size, self.num_phases
            )
            for axis, plane in zip(self.axes, self.planes, strict=True)
            if axis != 0
        }
        self._lr_sampling = None
        self.bank = self.create_bank() if bank is None else bank

    def bank_sampling(self):
        if self._lr_sampling is None:
            cfg = self.lr_config
            model = load_denoiser(self.lr_export, cfg).to(self.device)
            diffusion = build_diffusion(cfg).to(self.device)
            sampler = TileSampler(Predictor(model, diffusion, cfg, self.device))
            patch = cfg.patch_size
            plan = make_plan((patch,) * 3, patch, model.downsample_factor, 0)
            estimate = estimate_memory(
                plan,
                self.num_phases,
                cfg.model.generator.channels[0],
                self.device,
                probabilities=True,
            )
            self._lr_sampling = sampler, plan, estimate
        return self._lr_sampling

    def bank_depth(self):
        """The top-row depth of a random real side crop."""
        generator = self.random["bank"]
        axes = sorted(self.side_samplers)
        axis = axes[int(randint(len(axes), (), generator))]
        crop = self.side_samplers[axis].sample(1, generator)
        return float(crop.depth_origins[0]), float(crop.depth_extents[0])

    def bank_volume(self, origin, extent):
        seed = int(randint(2**62, (), self.random["bank"]))
        sampler, plan, estimate = self.bank_sampling()
        depth = DepthPlacement(self.lr_config, origin, extent)
        return sampler.sample(
            plan,
            seed=seed,
            inputs=TileInputs(self.lr_config, plan, self.device, depth),
            probabilities=True,
            storage=check_memory(estimate, self.device, "auto"),
        )

    def create_bank(self):
        volumes, origins, extents = [], [], []
        for _ in trange(self.config.lr_bank.size, desc="LR bank", dynamic_ncols=True):
            origin, extent = self.bank_depth()
            volumes.append(self.bank_volume(origin, extent))
            origins.append(origin)
            extents.append(extent)
        return Bank(
            volumes=torch.stack(volumes),
            depth_origins=torch.tensor(origins),
            depth_extents=torch.tensor(extents),
        )

    def refresh_bank(self, step):
        """Replace the oldest bank volume every refresh_every_steps."""
        every = self.config.lr_bank.refresh_every_steps
        if not every or not step or step % every:
            return
        bank = self.bank
        index = bank.next_index
        origin, extent = self.bank_depth()
        bank.volumes[index] = self.bank_volume(origin, extent)
        bank.depth_origins[index] = origin
        bank.depth_extents[index] = extent
        bank.next_index = (index + 1) % len(bank.volumes)

    def export_payload(self, step, model):
        return export_payload(self.config, step, model, lr=self.lr_export)

    def stage_state(self):
        return {"lr": self.lr_export, "bank": self.bank.state_dict()}

    def step(self, step, transition=None):
        self.refresh_bank(step)
        return super().step(step, transition)

    def prepare(self, step, transition):
        config = self.config
        batch = config.train.volume_batch_size
        generator = self.random["bank"]
        indices = randint(len(self.bank.volumes), (batch,), generator)
        low = flip_volumes(self.bank.volumes[indices].to(self.device), generator)
        coarse, level = corrupt_coarse(
            low, CORRUPTION_PROBABILITY, CORRUPTION_STRENGTH, generator
        )
        depths = self.row_depths(
            self.bank.depth_origins[indices], self.bank.depth_extents[indices]
        )
        return StepInputs(
            step=step,
            transition=self.sample_transition(transition),
            real=self.real_crops(),
            depths=depths,
            conditions={
                "coarse": resize_phases(coarse, (self.patch_size,) * 3),
                "corruption_level": level,
            },
            extra={"low": low},
            diagnostics={"corruption/level": level.mean()},
        )

    def objective(self, inputs, clean_probs):
        value, error = consistency_loss(
            clean_probs, inputs.extra["low"], CONSISTENCY_TOLERANCE
        )
        return self.config.loss.consistency * value, {
            "loss/consistency": value.detach(),
            "lr_mse": error.detach(),
        }
