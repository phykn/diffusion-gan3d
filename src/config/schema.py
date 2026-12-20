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
Probability = Annotated[float, Field(ge=0, le=1)]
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


class Generator(Settings):
    channels: tuple[Annotated[int, Field(ge=2)], ...] = Field(
        (16, 32, 64, 64), min_length=1
    )
    embedding_channels: PositiveInt = 128
    latent_channels: PositiveInt = 64
    # Sine and cosine pairs of the depth encoding (src/data/depth.py).
    depth_frequencies: PositiveInt = 4


class Critic(Settings):
    channels: tuple[PositiveInt, ...] = Field((32, 64, 128, 256), min_length=2)
    pyramid_min_size: int = Field(16, ge=2)


class SRCritic(Critic):
    channels: tuple[PositiveInt, ...] = Field((32, 64, 128), min_length=2)


class DiffusionSchedule(Settings):
    num_steps: PositiveInt = 10
    beta_min: NonNegativeFloat = 0.1
    beta_max: NonNegativeFloat = 20.0


class Model(Settings):
    generator: Generator = Generator()
    critic: Critic = Critic()
    diffusion: DiffusionSchedule = DiffusionSchedule()
    gradient_checkpointing: bool = False


class SRModel(Model):
    critic: SRCritic = SRCritic()


class RealTransition(Settings):
    weight: NonNegativeFloat = 0.1
    max_gap: PositiveInt = 8


class MirrorBalance(Settings):
    weight: NonNegativeFloat = 10.0
    max_gap: PositiveInt = 4
    tolerance: Probability = 0.02


class Consistency(Settings):
    weight: NonNegativeFloat = 10.0
    tolerance: NonNegativeFloat = 0.005


class Loss(Settings):
    # R1 and R2 share one weight (R3GAN).
    gradient_penalty: NonNegativeFloat = 0.5
    real_transition: RealTransition = RealTransition()
    mirror_balance: MirrorBalance = MirrorBalance()


class SRLoss(Loss):
    consistency: Consistency = Consistency()


class Optim(Settings):
    generator_lr: NonNegativeFloat = 0.00016
    critic_lr: NonNegativeFloat = 0.0001
    ema_decay: BelowOne = 0.999
    adam_betas: tuple[BelowOne, BelowOne] = (0.5, 0.9)


class BurnIn(Settings):
    """R3GAN burn-in: over `steps` the learning rates fall to lr_scale, the
    gradient penalty to penalty_scale, and Adam beta2 rises to beta2."""

    steps: NonNegativeInt = 5000
    lr_scale: NonNegativeFloat = 0.25
    penalty_scale: NonNegativeFloat = 0.1
    beta2: BelowOne = 0.99


class SRBurnIn(BurnIn):
    steps: NonNegativeInt = 2500


class Train(Settings):
    total_steps: PositiveInt = 10000
    real_batch_size: PositiveInt = 8
    volume_batch_size: PositiveInt = 1
    slice_pairs_per_plane: PositiveInt = 16
    # Export the EMA and log the section score; checkpoint for resume.
    export_every_steps: PositiveInt = 500
    checkpoint_every_steps: PositiveInt = 2500
    structure_every_steps: NonNegativeInt = 250
    evaluation_volumes: NonNegativeInt = 8
    mixed_precision: bool = True
    seed: NonNegativeInt = 0


class SRTrain(Train):
    total_steps: PositiveInt = 5000
    slice_pairs_per_plane: PositiveInt = 8


class LRBank(Settings):
    """Frozen LR volumes SR trains on; one is replaced every refresh_every_steps."""

    size: PositiveInt = 8
    refresh_every_steps: NonNegativeInt = 500


class Corruption(Settings):
    """Gaussian noise on the coarse SR input (noise conditioning augmentation)."""

    probability: Probability = 0.5
    strength: Probability = 0.2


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
    burn_in: BurnIn = BurnIn()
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
    burn_in: SRBurnIn = SRBurnIn()
    train: SRTrain = SRTrain()
    lr_bank: LRBank = LRBank()
    corruption: Corruption = Corruption()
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
