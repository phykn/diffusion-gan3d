from src.train.core import StepInputs, Trainer


class LRTrainer(Trainer):
    """LR learns the structure from noise; its only input besides x_t, time
    and latent is the depth of each z row."""

    def prepare(self, step, transition):
        real = self.real_crops()
        return StepInputs(
            step=step,
            transition=self.sample_transition(transition),
            real=real,
            depths=self.volume_depths(real),
            conditions={},
        )
