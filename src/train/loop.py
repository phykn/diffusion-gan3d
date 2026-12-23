from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.axes import AXIS_NAMES
from src.config.build import to_dict
from src.config.io import dump_yaml
from src.console import paint
from src.storage import torch_save
from src.train.checkpoint import FORMAT, VERSION, remove_checkpoint, save_checkpoint
from src.train.evaluation import SectionScore
from src.train.metrics import write_metrics
from src.train.stop import deferred_stop

DONE = ".done"


class TrainingRun:
    """One stage's step loop in its run folder; a stop signal saves at a step
    boundary.

    generator.pt always holds the last EMA weights; checkpoints keep the
    training state and a copy of the EMA weights of their step.
    """

    def __init__(self, trainer, root, payload=None):
        """payload: the checkpoint that the run continues."""
        self.trainer = trainer
        self.root = root
        self.archived_step = None
        self.path_maps = []
        evaluation = None
        if payload is not None:
            trainer.load_state_dict(payload)
            self.path_maps = payload["path_maps"]
            evaluation = payload["evaluation"]
        self.evaluate = SectionScore(trainer, evaluation)

    def train(self):
        config = self.trainer.config
        self.root.mkdir(parents=True)
        (self.root / "train.yaml").write_text(dump_yaml(config), encoding="utf-8")
        with (
            deferred_stop() as stop,
            SummaryWriter(self.root / "tensorboard") as writer,
            tqdm(
                range(self.trainer.completed_steps, config.train.total_steps),
                desc=f"{config.stage.upper()} train",
                dynamic_ncols=True,
            ) as bar,
        ):
            # True while trainer and saved files agree, so an interrupt may save.
            at_boundary = True
            try:
                for step in bar:
                    if stop.is_set():
                        raise KeyboardInterrupt
                    at_boundary = False
                    metrics = self.trainer.step(step)
                    at_boundary = True
                    write_metrics(writer, step + 1, metrics)
                    writer.flush()
                    at_boundary = False
                    self.save(step + 1, writer)
                    at_boundary = True
                    if stop.is_set():
                        raise KeyboardInterrupt
            except KeyboardInterrupt:
                if at_boundary:
                    if self.archived_step != self.trainer.completed_steps:
                        self.archive()
                    self.save_weights()
                raise
        return self.root

    def save(self, done, writer):
        """Checkpoint, export and score every export_every_steps and at the last
        step."""
        train = self.trainer.config.train
        last = done == train.total_steps
        export = last or done % train.export_every_steps == 0
        if export or done % train.checkpoint_every_steps == 0:
            self.archive()
        if export:
            self.save_weights()
            if last:
                (self.root / DONE).touch()
            # Last, since a kill during the half minute it takes in SR would
            # otherwise lose the steps since the previous export.
            self.score(done, writer)

    def archive(self):
        """Save a checkpoint; those of every checkpoint_every_steps and the
        newest one stay."""
        trainer = self.trainer
        payload = {
            "format": FORMAT,
            "version": VERSION,
            "stage": trainer.config.stage,
            "config": to_dict(trainer.config),
            "path_maps": self.path_maps,
            **trainer.state_dict(),
            "evaluation": self.evaluate.state_dict(),
        }
        save_checkpoint(payload, trainer.export(), self.root)
        previous, self.archived_step = self.archived_step, trainer.completed_steps
        # Only after the new one is complete, so a crash always leaves one.
        if previous and previous % trainer.config.train.checkpoint_every_steps:
            remove_checkpoint(self.root, previous)

    def save_weights(self):
        torch_save(self.trainer.export(), self.root / "generator.pt")

    def score(self, step, writer):
        scores = self.evaluate()
        if not scores:
            return
        metrics = {f"evaluation/{name}": value for name, value in scores.items()}
        write_metrics(writer, step, metrics)
        writer.flush()
        teeth = "  ".join(
            f"{name} {scores[key]:.1f}"
            for name in AXIS_NAMES
            if scores.get(key := f"teeth_{name}") is not None
        )
        line = f"step {step:>7}  structure {scores['structure']:.3f}  teeth {teeth}"
        tqdm.write(paint(line, "dim"))
