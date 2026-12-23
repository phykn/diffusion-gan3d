import copy
from dataclasses import dataclass, field

import torch

from src.axes import PLANES
from src.config.schema import LATENT_CHANNELS
from src.data.augment import flip_sections
from src.data.crops import CropSampler
from src.data.depth import encode_depth, voxel_depths
from src.device import gpu_amp
from src.export import build_denoiser, build_diffusion, export_payload
from src.rng import RunRandom, randint, randn
from src.train.burn_in import burn_in_values
from src.train.critics import build_critics, critic_losses
from src.train.losses.gan import relativistic_loss
from src.train.losses.mirror_balance import mirror_balance_loss
from src.train.losses.transition import real_transition_loss
from src.train.metrics import structure_metrics, to_numbers
from src.train.optimization import check_loss, step_optimizer, update_ema
from src.train.sections import Pairs, Sections, sample_sections


@dataclass(frozen=True)
class StepInputs:
    transition: int
    # The real crops {axis: Sections} of the step.
    real: dict
    # Row depths [V, patch] of the generated volumes.
    depths: torch.Tensor
    # Denoiser inputs besides x_t+1, time, latent and depth.
    conditions: dict = field(default_factory=dict)
    # The clean LR fractions that SR refines.
    low: torch.Tensor | None = None
    diagnostics: dict = field(default_factory=dict)


class Trainer:
    """State and update rules shared by both stages.

    One step: burn-in values, real crops and the generated volumes' depths, a
    generated pair (x_t, x_t+1) and its clean prediction, one update of every
    plane critic, then one generator update. The generator loss is the critic
    score, real transitions (at t = 0) and mirror balance; stage trainers
    (src/train/lr.py, sr.py) supply their inputs and any further terms.
    """

    # The LR export that an SR export carries.
    lr_export = None

    def __init__(self, config, device, planes):
        self.config = config
        self.device = torch.device(device)
        self.random = RunRandom(config.train.seed, device)
        self.patch_size = config.patch_size
        self.num_phases = config.data.num_phases
        # The planes with images, by the axis they are normal to.
        self.planes = {
            axis: plane for axis, plane in enumerate(PLANES) if plane in planes
        }
        self.samplers = {
            axis: CropSampler(
                planes[plane], config.data.sr_size, self.patch_size, self.num_phases
            )
            for axis, plane in self.planes.items()
        }
        self.side_axes = [axis for axis in self.planes if axis != 0]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.train.seed)
            denoiser = build_denoiser(config)
            critics = build_critics(config)
        self.denoiser = denoiser.to(self.device)
        self.ema = copy.deepcopy(self.denoiser).eval().requires_grad_(False)
        self.critics = critics.to(self.device)
        self.diffusion = build_diffusion(config)
        # The burn-in sets the rate and betas of every step.
        self.optimizers = {
            name: torch.optim.Adam(model.parameters(), fused=True)
            for name, model in {"generator": self.denoiser, **self.critics}.items()
        }
        # fp16 denoiser under the GradScaler on CUDA and MPS; the critics score
        # the generator's samples in fp16 on CUDA only: on MPS (torch 2.14) fp16
        # critics fault the GPU. Critic updates take R1/R2 every time and run
        # in fp32, where the double backward stays finite.
        self.denoiser_amp = gpu_amp(self.device)
        self.critic_amp = self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.denoiser_amp)
        self.updates = dict.fromkeys((*self.critics, "generator"), 0)
        self.completed_steps = 0

    def state_dict(self):
        return {
            "step": self.completed_steps,
            "models": {
                "generator": self.denoiser.state_dict(),
                "ema": self.ema.state_dict(),
                "critics": {
                    plane: critic.state_dict() for plane, critic in self.critics.items()
                },
            },
            "optimizers": {
                name: optimizer.state_dict()
                for name, optimizer in self.optimizers.items()
            },
            "scaler": self.scaler.state_dict(),
            "updates": dict(self.updates),
            "rng": self.random.state(),
        }

    def load_state_dict(self, state):
        models = state["models"]
        self.denoiser.load_state_dict(models["generator"])
        self.ema.load_state_dict(models["ema"])
        for plane, critic in self.critics.items():
            critic.load_state_dict(models["critics"][plane])
        for name, optimizer in self.optimizers.items():
            optimizer.load_state_dict(state["optimizers"][name])
        # Empty when saved on the CPU, which has no scaler.
        if state["scaler"]:
            self.scaler.load_state_dict(state["scaler"])
        self.updates = dict(state["updates"])
        self.random.load_state(state["rng"])
        self.completed_steps = state["step"]

    def export(self):
        """The export of the EMA weights after the last completed step."""
        return export_payload(
            self.config,
            self.completed_steps,
            self.ema.state_dict(),
            lr=self.lr_export,
        )

    def step(self, step, transition=None):
        """Run step number `step` at a random transition unless one is given;
        returns its metrics."""
        scheduled = self.apply_burn_in(step)
        if transition is None:
            timesteps = self.diffusion.timesteps
            transition = int(randint(timesteps, (), self.random["train"]))
        inputs = self.prepare(transition)
        previous, current, prediction = self.generate_pair(inputs)
        clean_probs = (prediction + 1.0) * 0.5
        fake = self.fake_pairs(inputs, previous, current)
        real = self.real_pairs(inputs)
        critic_metrics = self.update_critics(
            transition, fake, real, scheduled.penalty_scale
        )
        stepped, generator_metrics = self.update_generator(
            inputs, clean_probs, fake, real
        )
        self.scaler.update()
        if stepped:
            update_ema(self.ema, self.denoiser, scheduled.ema_decay)
        self.completed_steps = step + 1
        every = self.config.train.structure_every_steps
        structure = {}
        if every and self.completed_steps % every == 0:
            structure = structure_metrics(clean_probs, inputs.real)
        return to_numbers(
            {
                "sampling/transition": transition,
                **inputs.diagnostics,
                **critic_metrics,
                **generator_metrics,
                **structure,
                "amp/scale": self.scaler.get_scale(),
            }
        )

    def apply_burn_in(self, step):
        values = burn_in_values(self.config, step)
        for optimizer in self.optimizers.values():
            for group in optimizer.param_groups:
                group.update(lr=values.lr, betas=values.betas)
        return values

    def prepare(self, transition):
        """The StepInputs of one step."""
        raise NotImplementedError

    def generate_pair(self, inputs):
        """Run the reverse chain from noise to x_t+1 without gradients, then
        take the transition t step with them. Returns (x_t, x_t+1, x0 pred)."""
        conditions = {"depth": encode_depth(inputs.depths), **inputs.conditions}
        volumes = (len(inputs.depths), self.num_phases, *(self.patch_size,) * 3)
        current = self.noise(volumes)
        later = range(inputs.transition + 1, self.diffusion.timesteps)
        with torch.no_grad(), self.autocast(self.denoiser_amp):
            for transition in reversed(later):
                current, _ = self.denoise(current, transition, conditions)
        # Not in the context above: it caches the fp16 weights without gradients.
        with self.autocast(self.denoiser_amp):
            previous, prediction = self.denoise(current, inputs.transition, conditions)
        return previous, current, prediction

    def denoise(self, current, transition, conditions):
        """x_t from x_t+1, and the clean prediction it was drawn with."""
        latent = randn(
            (len(current), LATENT_CHANNELS), self.random["train"], self.device
        )
        prediction = self.denoiser(current, transition, latent, **conditions)
        noise = self.noise(current.shape) if transition else None
        previous = self.diffusion.sample_posterior(
            current, prediction, transition, noise
        )
        return previous, prediction

    def fake_pairs(self, inputs, previous, current):
        """Random sections of the generated volumes, per axis."""
        count = self.config.train.slice_pairs_per_plane
        encoded = encode_depth(inputs.depths)
        pairs = {}
        for axis in self.planes:
            sections, owners = sample_sections(
                (previous, current), axis, count, self.random["pairs"]
            )
            depth = None if axis == 0 else encoded[owners]
            flipped = flip_sections(sections, axis, self.random["augment"])
            pairs[axis] = Pairs(*flipped, depth)
        return pairs

    def real_pairs(self, inputs):
        """The real crops noised to the transition, per axis."""
        pairs = {}
        for axis, crops in inputs.real.items():
            clean = crops.images.mul(2.0).sub(1.0)
            noises = self.noise(clean.shape), self.noise(clean.shape)
            sections = self.diffusion.sample_pair(clean, inputs.transition, *noises)
            depth = None if axis == 0 else encode_depth(crops.depths)
            flipped = flip_sections(sections, axis, self.random["augment"])
            pairs[axis] = Pairs(*flipped, depth)
        return pairs

    def update_critics(self, transition, fake, real, penalty_scale):
        """Step every plane critic once; returns the metrics."""
        gamma = self.config.loss.gradient_penalty * penalty_scale
        metrics, adversarial, penalties = {}, [], []
        for axis, plane in self.planes.items():
            self.optimizers[plane].zero_grad()
            losses = critic_losses(
                self.critics[plane], real[axis], fake[axis], transition, gamma
            )
            check_loss(losses.total, f"critic {plane}")
            _, gradient = self.step_optimizer(plane, losses.total)
            adversarial.append(losses.adversarial)
            penalties.append(losses.r1 + losses.r2)
            metrics |= {
                f"score/{plane}/real": losses.real_score,
                f"score/{plane}/fake": losses.fake_score,
                f"critic/{plane}": losses.adversarial,
                f"r1/{plane}": losses.r1,
                f"r2/{plane}": losses.r2,
                **gradient,
            }
        metrics["loss/critic"] = torch.stack(adversarial).mean()
        metrics["loss/gradient_penalty"] = torch.stack(penalties).mean()
        return metrics

    def update_generator(self, inputs, clean_probs, fake, real):
        """Step the generator once; returns whether it stepped and the metrics."""
        self.optimizers["generator"].zero_grad()
        self.critics.requires_grad_(False)
        # The critics score the fake pairs, so the critics' precision applies.
        with self.autocast(self.critic_amp):
            adversarial = self.adversarial_loss(inputs.transition, fake, real)
        total, metrics = adversarial, {}
        for term, values in self.generator_terms(inputs, clean_probs):
            total = total + term
            metrics |= values
        check_loss(total, "generator")
        stepped, gradient = self.step_optimizer("generator", total)
        self.critics.requires_grad_(True)
        return stepped, {
            "loss/generator": adversarial,
            "loss/generator_total": total,
            **metrics,
            **gradient,
        }

    def step_optimizer(self, name, loss):
        self.scaler.scale(loss).backward()
        stepped, metrics = step_optimizer(self.optimizers[name], self.scaler, name)
        self.updates[name] += stepped
        return stepped, metrics

    def adversarial_loss(self, transition, fake, real):
        losses = []
        for axis, plane in self.planes.items():
            critic = self.critics[plane]
            fake_scores = critic(*fake[axis], transition)
            real_scores = critic(*real[axis], transition)
            losses.append(relativistic_loss(fake_scores, real_scores))
        return torch.stack(losses).mean()

    def generator_terms(self, inputs, clean_probs):
        """The weighted loss terms besides the critics' score, each with its
        metrics."""
        loss = self.config.loss
        # At transition 0 only: there the prediction is the sample.
        if loss.real_transition > 0 and inputs.transition == 0:
            sections = self.side_sections(inputs, clean_probs)
            value, metrics = real_transition_loss(sections)
            metrics["loss/real_transition"] = value
            yield loss.real_transition * value, metrics
        # The prediction of every transition must keep the mirror symmetry.
        if loss.mirror_balance > 0:
            value, metrics = mirror_balance_loss(clean_probs)
            metrics["loss/mirror_balance"] = value
            yield loss.mirror_balance * value, metrics

    def side_sections(self, inputs, clean_probs):
        """(real, generated) Sections per side axis, unflipped, so directions
        keep their meaning. Not xy: the depth of a real xy section is unknown,
        and its phase fractions depend on it."""
        count = self.config.train.slice_pairs_per_plane
        sections = {}
        for axis in self.side_axes:
            (images,), owners = sample_sections(
                (clean_probs,), axis, count, self.random["pairs"]
            )
            generated = Sections(images, inputs.depths[owners])
            sections[axis] = inputs.real[axis], generated
        return sections

    def real_crops(self):
        """real_batch_size crops per axis; side crops carry row depths."""
        crops = {}
        for axis, sampler in self.samplers.items():
            sample = sampler.sample(
                self.config.train.real_batch_size, self.random["data"]
            )
            depths = None
            if axis != 0:
                depths = self.row_depths(sample.depth_origins, sample.depth_extents)
            crops[axis] = Sections(sample.images.to(self.device), depths)
        return crops

    def row_depths(self, origins, extents):
        return voxel_depths(
            self.patch_size,
            origins,
            self.config.pixels_per_voxel,
            extents,
            self.device,
        )

    def noise(self, shape):
        return torch.randn(shape, generator=self.random["noise"], device=self.device)

    def autocast(self, enabled):
        return torch.autocast(self.device.type, dtype=torch.float16, enabled=enabled)
