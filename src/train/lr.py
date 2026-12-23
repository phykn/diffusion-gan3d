from src.rng import randint
from src.train.core import StepInputs, Trainer


class LRTrainer(Trainer):
    """LR learns the structure from noise; its only input besides x_t, time
    and latent is the depth of each z row."""

    def prepare(self, transition):
        real = self.real_crops()
        # Every volume sits at the depth of a real crop of one side plane.
        axis = self.side_axes[
            int(randint(len(self.side_axes), (), self.random["train"]))
        ]
        volumes = self.config.train.volume_batch_size
        return StepInputs(transition, real, depths=real[axis].depths[:volumes])
