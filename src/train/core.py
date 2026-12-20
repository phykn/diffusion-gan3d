import copy
from dataclasses import dataclass, field

import torch
from torch import nn

from src.axes import PLANES
from src.data.augment import flip_sections
from src.data.crops import CropSampler
from src.data.depth import depth_channels, encode_depth, voxel_depths
from src.device import gpu_amp, wide_dtype
from src.export import build_denoiser, build_diffusion, export_payload
from src.model.critic import PairCritic2D
from src.rng import RunRandom, randint, randn
from src.train.burn_in import burn_in_values
from src.train.losses.gan import critic_objective, relativistic_loss
from src.train.losses.mirror_balance import mirror_balance_loss
from src.train.losses.transition import real_transition_loss
from src.train.metrics import structure_metrics


@dataclass
class RealCrops:
    """Real sections of one plane for one step, on the training device."""

    images: torch.Tensor  # [B, K, p, p] phase fractions
    depths: torch.Tensor | None = None  # [B, p] row depths (side planes)
    origins: torch.Tensor | None = None  # [B] source row of the crop top
    extents: torch.Tensor | None = None  # [B] source image heights


@dataclass
class Pairs:
    """Sections (x_t, x_t+1) of one plane, with the depth of their rows."""

    previous: torch.Tensor
    current: torch.Tensor
    depth: torch.Tensor | None = None  # [B, 2F, rows] encoded (side planes)


@dataclass
class StepInputs:
    step: int
    transition: int
    real: dict[int, RealCrops]
    depths: torch.Tensor  # [V, p] row depths of the generated volumes
    conditions: dict  # denoiser inputs besides x_t, time and latent
    extra: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)


def build_ema(model):
    ema = copy.deepcopy(model)
    ema.eval()
    for parameter in ema.parameters():
        parameter.requires_grad_(False)
    return ema


@torch.no_grad()
def update_ema(ema, model, decay):
    for ema_parameter, parameter in zip(
        ema.parameters(), model.parameters(), strict=True
    ):
        ema_parameter.lerp_(parameter, 1.0 - decay)
    for ema_buffer, buffer in zip(ema.buffers(), model.buffers(), strict=True):
        ema_buffer.copy_(buffer)


def build_critics(config):
    """One pair critic per plane; side planes also read the row depths."""
    critic = config.model.critic
    channels = depth_channels(config.model.generator.depth_frequencies)
    return nn.ModuleDict(
        {
            plane: PairCritic2D(
                num_phases=config.data.num_phases,
                channels=critic.channels,
                embedding_channels=config.model.generator.embedding_channels,
                depth_channels=0 if plane == "xy" else channels,
                gradient_checkpointing=config.model.gradient_checkpointing,
                pyramid_min_size=critic.pyramid_min_size,
            )
            for plane in PLANES
            if plane in config.data.images
        }
    )


def validate_loss(loss, name):
    if not bool(torch.isfinite(loss.detach())):
        raise FloatingPointError(f"non-finite {name} loss; optimizer was not stepped.")
    return loss


def step_optimizer(optimizer, scaler, name):
    """Step unless the gradient is not finite (an error without AMP); return
    whether it stepped and the gradient metrics."""
    scaler.unscale_(optimizer)
    grads = [
        p.grad.detach().float()
        for group in optimizer.param_groups
        for p in group["params"]
        if p.grad is not None
    ]
    if not grads:
        raise RuntimeError(f"{name} has no gradients.")
    dtype = wide_dtype(grads[0].device)
    norm = torch.stack([torch.linalg.vector_norm(g, dtype=dtype) for g in grads]).norm()
    finite = bool(torch.isfinite(norm))
    if not finite and not scaler.is_enabled():
        raise FloatingPointError(
            f"non-finite {name} gradient; optimizer was not stepped."
        )
    scaler.step(optimizer)
    return finite, {
        f"gradient/{name}": norm if finite else None,
        f"skipped/{name}": int(not finite),
    }


def sample_sections(volumes, axis, count, generator):
    """count random sections normal to axis, the same ones of every volume
    [B, C, D, H, W], and the batch index of each."""
    dim = axis + 2
    batch, size = volumes[0].shape[0], volumes[0].shape[dim]
    choices = randint(batch * size, (count,), generator, volumes[0].device)
    owners = choices // size
    indices = (owners, slice(None), choices % size)
    return tuple(volume.movedim(dim, 2)[indices] for volume in volumes), owners


class Trainer:
    """State and update rules shared by both stages.

    One step: burn-in values, real crops and the generated volumes' depths, a
    generated pair (x_t, x_t+1) and its clean prediction, one update of every
    plane critic, then one generator update. The generator loss is the critic
    score, real transitions (at t = 0) and mirror balance; stage trainers
    (src/train/lr.py, sr.py) supply their inputs and any further terms.
    """

    def __init__(self, config, device, planes):
        self.config = config
        self.device = torch.device(device)
        self.random = RunRandom(config.train.seed, device)
        self.planes = tuple(plane for plane in PLANES if plane in planes)
        self.axes = tuple(PLANES.index(plane) for plane in self.planes)
        self.side_axes = tuple(axis for axis in self.axes if axis != 0)
        self.patch_size = config.patch_size
        self.num_phases = config.data.num_phases
        self.frequencies = config.model.generator.depth_frequencies
        self.pixels_per_voxel = config.pixels_per_voxel
        self.samplers = {
            PLANES.index(plane): CropSampler(
                images, config.data.sr_size, self.patch_size, self.num_phases
            )
            for plane, images in planes.items()
        }
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.train.seed)
            denoiser = build_denoiser(config)
            critics = build_critics(config)
        self.denoiser = denoiser.to(self.device)
        self.ema = build_ema(self.denoiser)
        self.critics = critics.to(self.device)
        self.diffusion = build_diffusion(config).to(self.device)
        betas = tuple(config.optim.adam_betas)
        self.optimizers = {
            "generator": self._adam(self.denoiser, config.optim.generator_lr, betas),
            **{
                plane: self._adam(critic, config.optim.critic_lr, betas)
                for plane, critic in self.critics.items()
            },
        }
        mixed = config.train.mixed_precision
        # fp16 denoiser under the GradScaler on CUDA and MPS; the critics score
        # the generator's samples in fp16 on CUDA only: on MPS (torch 2.14) fp16
        # critics fault the GPU. Critic updates take R1/R2 every time and run
        # in fp32, where the double backward stays finite.
        self.denoiser_amp = gpu_amp(mixed, self.device)
        self.critic_amp = mixed and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.denoiser_amp)
        self.updates = {name: 0 for name in (*self.critics, "generator")}
        self.completed_steps = 0

    @staticmethod
    def _adam(module, lr, betas):
        return torch.optim.Adam(module.parameters(), lr=lr, betas=betas, fused=True)

    def prepare(self, step, transition):
        raise NotImplementedError

    def objective(self, inputs, clean_probs):
        """Stage-specific generator terms: (loss or None, metrics)."""
        return None, {}

    def export_payload(self, step, model):
        """The stage's export of EMA weights model at step (SR adds its LR)."""
        return export_payload(self.config, step, model)

    def stage_state(self):
        return {}

    def state_dict(self):
        return {
            "models": {
                "generator": self.denoiser.state_dict(),
                "ema": self.ema.state_dict(),
                "critics": {
                    name: model.state_dict() for name, model in self.critics.items()
                },
            },
            "optimizers": {
                name: opt.state_dict() for name, opt in self.optimizers.items()
            },
            "scaler": self.scaler.state_dict(),
            "updates": dict(self.updates),
            "rng": self.random.state(),
            **self.stage_state(),
        }

    def load_state_dict(self, state):
        models = state["models"]
        if (
            models["critics"].keys() != self.critics.keys()
            or state["optimizers"].keys() != self.optimizers.keys()
        ):
            raise ValueError("critic planes do not match the checkpoint.")
        self.denoiser.load_state_dict(models["generator"])
        self.ema.load_state_dict(models["ema"])
        for name, critic in self.critics.items():
            critic.load_state_dict(models["critics"][name])
        for name, optimizer in self.optimizers.items():
            optimizer.load_state_dict(state["optimizers"][name])
        if state["scaler"]:
            self.scaler.load_state_dict(state["scaler"])
        self.updates = dict(state["updates"])
        self.random.load_state(state["rng"])
        self.completed_steps = state["step"]

    def step(self, step, transition=None):
        scheduled = self.apply_burn_in(step)
        self.denoiser.train()
        self.critics.train()
        inputs = self.prepare(step, transition)
        previous, current, prediction = self.generate_pair(inputs)
        clean_probs = (prediction + 1.0) * 0.5
        fake = self.fake_pairs(previous, current, inputs)
        real = self.real_pairs(inputs)
        critic_metrics = self.update_critics(inputs.transition, fake, real, scheduled)
        updated, generator_metrics = self.update_generator(
            inputs, clean_probs, fake, real
        )
        self.scaler.update()
        structure = self.measure_structure(step, inputs, clean_probs)
        self.completed_steps = step + 1
        if updated:
            update_ema(self.ema, self.denoiser, scheduled.ema_decay)
        return materialize(
            {
                "sampling/transition": inputs.transition,
                **inputs.diagnostics,
                **critic_metrics,
                **generator_metrics,
                **structure,
                "amp/scale": self.scaler.get_scale(),
            }
        )

    def apply_burn_in(self, step):
        values = burn_in_values(self.config, step)
        for name, optimizer in self.optimizers.items():
            lr = values.generator_lr if name == "generator" else values.critic_lr
            for group in optimizer.param_groups:
                group["lr"] = lr
                group["betas"] = values.betas
        return values

    def sample_transition(self, transition=None):
        if transition is not None:
            return transition
        timesteps = self.diffusion.timesteps
        return int(torch.randint(timesteps, (), generator=self.random["train"]))

    def real_crops(self):
        """real_batch_size crops of every plane; side crops carry row depths."""
        count = self.config.train.real_batch_size
        crops = {}
        for axis in self.axes:
            sample = self.samplers[axis].sample(count, self.random["data"])
            real = RealCrops(images=sample.images.to(self.device))
            if axis != 0:
                real.origins = sample.depth_origins
                real.extents = sample.depth_extents
                real.depths = self.row_depths(real.origins, real.extents)
            crops[axis] = real
        return crops

    def row_depths(self, origins, extents):
        return voxel_depths(
            self.patch_size, origins, self.pixels_per_voxel, extents, self.device
        )

    def volume_depths(self, real):
        """The row depths of the generated volumes, each from a real side
        crop of this step on a randomly chosen side plane."""
        generator = self.random["train"]
        axis = self.side_axes[int(randint(len(self.side_axes), (), generator))]
        batch = self.config.train.volume_batch_size
        return real[axis].depths[:batch]

    def encode(self, depths):
        return encode_depth(depths, self.frequencies)

    def generate_pair(self, inputs):
        """Run the reverse chain from noise to x_t+1 without gradients, then
        take the transition t step with them. Returns (x_t, x_t+1, x0 pred)."""
        transition = inputs.transition
        conditions = {"depth": self.encode(inputs.depths), **inputs.conditions}
        batch = len(inputs.depths)
        shape = (batch, self.num_phases, *(self.patch_size,) * 3)
        current = self.noise(shape)
        timesteps = self.diffusion.timesteps
        with torch.no_grad(), self.autocast(self.denoiser_amp):
            for index in reversed(range(transition + 1, timesteps)):
                prediction = self.denoiser(
                    current,
                    self.make_time(index, batch),
                    self.latent(batch),
                    **conditions,
                )
                current = self.diffusion.sample_posterior(
                    current, prediction, index, self.noise(shape)
                )
        latent = self.latent(batch)
        noise = self.noise(shape) if transition else None
        with self.autocast(self.denoiser_amp):
            prediction = self.denoiser(
                current, self.make_time(transition, batch), latent, **conditions
            )
            previous = self.diffusion.sample_posterior(
                current, prediction, transition, noise
            )
        return previous, current, prediction

    def make_time(self, transition, batch):
        return torch.full((batch,), transition, device=self.device, dtype=torch.long)

    def latent(self, batch):
        channels = self.config.model.generator.latent_channels
        return randn((batch, channels), self.random["train"], self.device)

    def noise(self, shape):
        return torch.randn(shape, generator=self.random["noise"], device=self.device)

    def autocast(self, enabled):
        return torch.autocast(
            device_type=self.device.type, dtype=torch.float16, enabled=enabled
        )

    def fake_pairs(self, previous, current, inputs):
        count = self.config.train.slice_pairs_per_plane
        encoded = self.encode(inputs.depths)
        pairs = {}
        for axis in self.axes:
            sections, owners = sample_sections(
                (previous, current), axis, count, self.random["pairs"]
            )
            depth = encoded[owners] if axis != 0 else None
            flipped = flip_sections(sections, axis, self.random["augment"])
            pairs[axis] = Pairs(*flipped, depth)
        return pairs

    def real_pairs(self, inputs):
        pairs = {}
        for axis in self.axes:
            real = inputs.real[axis]
            images = real.images.mul(2.0).sub(1.0)
            sections = self.diffusion.sample_pair(
                images,
                inputs.transition,
                self.noise(images.shape),
                self.noise(images.shape),
            )
            depth = None if real.depths is None else self.encode(real.depths)
            flipped = flip_sections(sections, axis, self.random["augment"])
            pairs[axis] = Pairs(*flipped, depth)
        return pairs

    def update_critics(self, transition, fake, real, scheduled):
        """Step every plane critic once; return the metrics."""
        gamma = self.config.loss.gradient_penalty * scheduled.penalty_scale
        weight = 1.0 / len(self.axes)
        metrics = {}
        adversarial, penalties = [], []
        for axis, plane in zip(self.axes, self.planes, strict=True):
            optimizer = self.optimizers[plane]
            optimizer.zero_grad(set_to_none=True)
            losses, real_score, fake_score = self.critic_losses(
                plane, transition, real[axis], fake[axis], gamma
            )
            metrics[f"score/{plane}/real"] = real_score[0].detach().mean()
            metrics[f"score/{plane}/fake"] = fake_score[0].detach().mean()
            metrics[f"critic/{plane}"] = losses.adversarial.detach()
            metrics[f"r1/{plane}"] = losses.r1.detach()
            metrics[f"r2/{plane}"] = losses.r2.detach()
            loss = validate_loss(losses.total, f"critic {plane}")
            self.scaler.scale(loss * weight).backward()
            stepped, gradient = step_optimizer(optimizer, self.scaler, plane)
            metrics.update(gradient)
            if stepped:
                self.updates[plane] += 1
            adversarial.append(losses.adversarial.detach())
            penalties.append((losses.r1 + losses.r2).detach())
        metrics["loss/critic"] = torch.stack(adversarial).mean()
        metrics["loss/gradient_penalty"] = torch.stack(penalties).mean()
        return metrics

    def critic_losses(self, plane, transition, real, fake, gamma):
        """Adversarial and R1/R2 losses of one plane, with the real and fake scores."""
        # Detached copies keep the shared pairs gradient-free for the generator.
        real = Pairs(
            real.previous.detach().requires_grad_(True),
            real.current.detach(),
            real.depth,
        )
        fake = Pairs(
            fake.previous.detach().float().requires_grad_(True),
            fake.current.detach().float(),
            fake.depth,
        )
        critic = self.critics[plane]
        real_score = self.score(critic, real, transition)
        fake_score = self.score(critic, fake, transition)
        losses = critic_objective(
            relativistic_loss(real_score, fake_score),
            real_score,
            fake_score,
            (real.previous,),
            (fake.previous,),
            gamma,
        )
        return losses, real_score, fake_score

    def score(self, critic, pairs, transition):
        return critic(
            pairs.previous,
            pairs.current,
            self.make_time(transition, len(pairs.previous)),
            pairs.depth,
        )

    def update_generator(self, inputs, clean_probs, fake, real):
        """Step the generator once; return whether it stepped and its metrics."""
        optimizer = self.optimizers["generator"]
        optimizer.zero_grad(set_to_none=True)
        self.critics.requires_grad_(False)
        try:
            # The critics score the fake pairs, so the critics' precision applies.
            with self.autocast(self.critic_amp):
                adversarial = self.adversarial_loss(inputs.transition, fake, real)
            total, metrics = adversarial, {}
            for value, values in (
                self.real_transition_term(inputs, clean_probs),
                self.mirror_balance_term(clean_probs),
                self.objective(inputs, clean_probs),
            ):
                metrics.update(values)
                if value is not None:
                    total = total + value
            total = validate_loss(total, "generator")
            self.scaler.scale(total).backward()
            stepped, gradient = step_optimizer(optimizer, self.scaler, "generator")
            if stepped:
                self.updates["generator"] += 1
        finally:
            self.critics.requires_grad_(True)
        return stepped, {
            "loss/generator": adversarial.detach(),
            "loss/generator_total": total.detach(),
            **metrics,
            **gradient,
        }

    def adversarial_loss(self, transition, fake, real):
        losses = [
            relativistic_loss(
                self.score(self.critics[plane], fake[axis], transition),
                self.score(self.critics[plane], real[axis], transition),
            )
            for axis, plane in zip(self.axes, self.planes, strict=True)
        ]
        return torch.stack(losses).mean()

    def real_transition_term(self, inputs, clean_probs):
        """Real transitions of the clean prediction, at transition 0 only:
        there the prediction is the sample."""
        real_transition = self.config.loss.real_transition
        if not (real_transition.weight > 0 and inputs.transition == 0):
            return None, {}
        real, fake, real_depths, fake_depths = {}, {}, {}, {}
        count = self.config.train.slice_pairs_per_plane
        for axis in self.axes:
            crops = inputs.real[axis]
            real[axis] = crops.images
            # Unflipped sections, so directions keep their meaning.
            (sections,), owners = sample_sections(
                (clean_probs,), axis, count, self.random["pairs"]
            )
            fake[axis] = sections
            if axis != 0:
                real_depths[axis] = crops.depths
                fake_depths[axis] = inputs.depths[owners]
        value, metrics = real_transition_loss(
            real, fake, real_transition.max_gap, real_depths, fake_depths
        )
        metrics["loss/real_transition"] = value.detach()
        return real_transition.weight * value, metrics

    def mirror_balance_term(self, clean_probs):
        mirror_balance = self.config.loss.mirror_balance
        if not mirror_balance.weight > 0:
            return None, {}
        # The x0 prediction of every transition must keep the mirror symmetry.
        value, metrics = mirror_balance_loss(
            clean_probs, mirror_balance.max_gap, mirror_balance.tolerance
        )
        metrics["loss/mirror_balance"] = value.detach()
        return mirror_balance.weight * value, metrics

    def measure_structure(self, step, inputs, clean_probs):
        every = self.config.train.structure_every_steps
        if not every or (step + 1) % every:
            return {}
        real = {axis: crops.images for axis, crops in inputs.real.items()}
        return structure_metrics(clean_probs, real)


def materialize(scalars):
    """The scalars with each tensor turned into a Python number (one sync)."""
    keys = [key for key, value in scalars.items() if isinstance(value, torch.Tensor)]
    result = dict(scalars)
    if not keys:
        return result
    device = scalars[keys[0]].device
    dtype = wide_dtype(device)
    numbers = (
        torch.stack(
            [
                scalars[key].detach().to(device=device, dtype=dtype).reshape(())
                for key in keys
            ]
        )
        .cpu()
        .tolist()
    )
    for key, number in zip(keys, numbers, strict=True):
        kind = scalars[key].dtype
        if kind == torch.bool:
            result[key] = bool(number)
        else:
            result[key] = float(number) if kind.is_floating_point else int(number)
    return result
