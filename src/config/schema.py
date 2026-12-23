from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveInt,
)

Plane = Literal["xy", "xz", "yz"]
BelowOne = Annotated[float, Field(ge=0, lt=1)]
Folders = Annotated[tuple[str, ...], Field(min_length=1)]


class Settings(BaseModel):
    model_config = ConfigDict(
        frozen=True, extra="forbid", strict=True, allow_inf_nan=False
    )


class GenerationSettings(Settings):
    """config/generation.yaml: how strongly DPS follows anchors and target fractions,
    and how many voxels neighbouring tiles share."""

    guidance: NonNegativeFloat
    overlap: NonNegativeInt


class Sample(Settings):
    """A config/samples/*.yaml file."""

    images: dict[Plane, str | Folders] = Field(min_length=1)
    sr_size: PositiveInt
    lr_size: PositiveInt
    num_phases: int | None = Field(None, ge=1, le=256)
    # Training settings per stage, over the code defaults below.
    lr: dict | None = None
    sr: dict | None = None


class Data(Settings):
    images: dict[Plane, Folders] = Field(min_length=1)
    num_phases: int = Field(ge=1, le=256)
    # Training crops are sr_size source pixels; LR sees them at lr_size voxels.
    sr_size: PositiveInt
    lr_size: PositiveInt
    # Height of every side image in source pixels; None when they differ.
    depth_extent: PositiveInt | None = None

    @property
    def scale(self):
        return self.sr_size // self.lr_size


# Fixed settings, from the papers the method follows; not in the sample files.
# Diffusion-GAN VP schedule (Xiao et al. 2022).
BETA_MIN, BETA_MAX = 0.1, 20.0
# Time/latent embedding widths of the denoiser and critics.
EMBEDDING_CHANNELS = 128
LATENT_CHANNELS = 64
# Sine-cosine pairs of the depth encoding (src/data/depth.py).
DEPTH_FREQUENCIES = 4
# Smallest critic pyramid scale.
PYRAMID_MIN_SIZE = 16
# R3GAN optimizer and burn-in (Huang et al. 2024): Adam beta1 0, beta2 0.9 -> 0.99,
# learning rate and R1/R2 weight to 1/4 and 1/10 over the burn-in.
ADAM_BETA1 = 0.0
BETA2_START, BETA2_END = 0.9, 0.99
BURN_IN_LR_SCALE = 0.25
BURN_IN_PENALTY_SCALE = 0.1
# Gaps of the phase-pair statistics and the free error of each loss.
TRANSITION_MAX_GAP = 8
MIRROR_MAX_GAP = 4
MIRROR_TOLERANCE = 0.02
CONSISTENCY_TOLERANCE = 0.005
# SR noise conditioning augmentation (Ho et al. 2022): with this probability the
# coarse input gets noise of a level drawn from [0, CORRUPTION_STRENGTH].
CORRUPTION_PROBABILITY = 0.5
CORRUPTION_STRENGTH = 0.2
# RePaint (Lugmayr et al. 2022) with anchors: each guided step runs this many
# times, the anchored voxels set to their noised values and the state noised
# back one step between runs. Over 8 seeds 5 runs raised the anchor match from
# 91.5% to 96.8% and evened the change next to the anchor planes; 10 added little.
RESAMPLE_ROUNDS = 5


class Generator(Settings):
    channels: tuple[Annotated[int, Field(ge=2)], ...] = Field(
        (16, 32, 64, 64), min_length=1
    )


class Critic(Settings):
    channels: tuple[PositiveInt, ...] = Field((32, 64, 128, 256), min_length=2)


class SRCritic(Critic):
    channels: tuple[PositiveInt, ...] = Field((32, 64, 128), min_length=2)


class DiffusionSchedule(Settings):
    num_steps: PositiveInt = 10


class Model(Settings):
    generator: Generator = Generator()
    critic: Critic = Critic()
    diffusion: DiffusionSchedule = DiffusionSchedule()
    gradient_checkpointing: bool = False


class SRModel(Model):
    critic: SRCritic = SRCritic()


class Loss(Settings):
    # R1 and R2 share one weight (R3GAN).
    gradient_penalty: NonNegativeFloat = 0.5
    real_transition: NonNegativeFloat = 0.1
    mirror_balance: NonNegativeFloat = 10.0


class SRLoss(Loss):
    consistency: NonNegativeFloat = 10.0


class Optim(Settings):
    # One rate for the generator and the critics (R3GAN).
    lr: NonNegativeFloat = 0.0002
    ema_decay: BelowOne = 0.999


class Train(Settings):
    total_steps: PositiveInt = 20000
    # R3GAN burn-in: cosine schedules over the first steps (src/train/burn_in.py).
    burn_in_steps: NonNegativeInt = 5000
    real_batch_size: PositiveInt = 8
    volume_batch_size: PositiveInt = 1
    slice_pairs_per_plane: PositiveInt = 16
    # Export the EMA, log the section score and checkpoint for resume; only the
    # checkpoints of every checkpoint_every_steps and the newest one stay.
    export_every_steps: PositiveInt = 500
    checkpoint_every_steps: PositiveInt = 2500
    structure_every_steps: NonNegativeInt = 250
    evaluation_volumes: NonNegativeInt = 8
    seed: NonNegativeInt = 0


class SRTrain(Train):
    total_steps: PositiveInt = 10000
    burn_in_steps: NonNegativeInt = 2500
    slice_pairs_per_plane: PositiveInt = 8


class LRBank(Settings):
    """Frozen LR volumes SR trains on; one is replaced every refresh_every_steps.
    Replaced slowly, the critics memorize them and tell generated sections by
    their layout and depth, which SR cannot change, instead of by structure."""

    size: PositiveInt = 8
    refresh_every_steps: NonNegativeInt = 10


class Source(Settings):
    lr_run: str | None = None
    lr_step: int | None = None


class LRConfig(Settings):
    stage: Literal["lr"] = "lr"
    nickname: str = ""
    data: Data
    model: Model = Model()
    loss: Loss = Loss()
    optim: Optim = Optim()
    train: Train = Train()

    @property
    def patch_size(self):
        return self.data.lr_size

    @property
    def pixels_per_voxel(self):
        return self.data.sr_size / self.patch_size


class SRConfig(Settings):
    stage: Literal["sr"] = "sr"
    nickname: str = ""
    data: Data
    model: SRModel = SRModel()
    loss: SRLoss = SRLoss()
    optim: Optim = Optim()
    train: SRTrain = SRTrain()
    lr_bank: LRBank = LRBank()
    source: Source = Source()

    @property
    def patch_size(self):
        return self.data.sr_size

    @property
    def pixels_per_voxel(self):
        return 1.0


CONFIG_TYPES = {"lr": LRConfig, "sr": SRConfig}
STAGES = tuple(CONFIG_TYPES)


def is_section(setting):
    kind = setting.annotation
    return isinstance(kind, type) and issubclass(kind, Settings)
