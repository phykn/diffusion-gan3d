from src.config.schema import CORRUPTION_PROBABILITY, CORRUPTION_STRENGTH
from src.data.resize import resize_phases
from src.export import check_export
from src.rng import rand, randn
from src.train.bank import Bank
from src.train.core import StepInputs, Trainer
from src.train.losses.consistency import consistency_loss


class SRTrainer(Trainer):
    """SR refines the volumes of a frozen LR model (src/train/bank.py)."""

    def __init__(self, config, device, planes, lr_export, bank_state=None):
        super().__init__(config, device, planes)
        self.lr_export = check_export(lr_export, "lr")
        self.bank = Bank(
            config.lr_bank,
            self.lr_export,
            [self.samplers[axis] for axis in self.side_axes],
            self.random["bank"],
            self.device,
            state=bank_state,
        )

    def state_dict(self):
        return {
            **super().state_dict(),
            "lr": self.lr_export,
            "bank": self.bank.state_dict(),
        }

    def step(self, step, transition=None):
        self.bank.refresh(step)
        return super().step(step, transition)

    def prepare(self, transition):
        low, origins, extents = self.bank.draw(self.config.train.volume_batch_size)
        coarse, level = corrupt_coarse(
            low, CORRUPTION_PROBABILITY, CORRUPTION_STRENGTH, self.random["bank"]
        )
        return StepInputs(
            transition,
            self.real_crops(),
            depths=self.row_depths(origins, extents),
            conditions={
                "coarse": resize_phases(coarse, (self.patch_size,) * 3),
                "corruption_level": level,
            },
            low=low,
            diagnostics={"corruption/level": level.mean()},
        )

    def generator_terms(self, inputs, clean_probs):
        yield from super().generator_terms(inputs, clean_probs)
        value, error = consistency_loss(clean_probs, inputs.low)
        metrics = {"loss/consistency": value, "lr_mse": error}
        yield self.config.loss.consistency * value, metrics


def corrupt_coarse(low, probability, strength, generator):
    """Gaussian noise on LR fractions (noise conditioning augmentation, Ho et
    al. 2022): with `probability`, x = 2 low - 1 becomes sqrt(1 - s^2) x + s e
    with s uniform in [0, strength]. Returns the fractions and s per volume."""
    count = len(low)
    active = rand((count,), generator, low.device) < probability
    level = rand((count,), generator, low.device) * strength * active
    s = level.view(-1, 1, 1, 1, 1)
    noise = randn(low.shape, generator, low.device)
    signal = low.mul(2).sub(1)
    corrupted = (1 - s.square()).sqrt() * signal + s * noise
    return corrupted.add(1).mul(0.5), level
