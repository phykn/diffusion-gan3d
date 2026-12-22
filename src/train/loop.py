import signal
from contextlib import contextmanager
from threading import Event, current_thread, main_thread

from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.axes import AXIS_NAMES
from src.config.build import to_dict
from src.config.io import save_yaml
from src.console import paint, warning
from src.export import write_export
from src.train.checkpoint import FORMAT, VERSION, save_checkpoint
from src.train.evaluation import SectionScore
from src.train.metrics import write_metrics

DONE = ".done"


class TrainingRun:
    """One stage's step loop in its run folder; Ctrl+C saves at a step boundary.

    generator.pt always holds the last EMA weights; checkpoints keep the
    training state and a copy of the EMA weights of their step.
    """

    def __init__(self, trainer, root, payload=None):
        self.trainer = trainer
        self.root = root
        self.path_maps = [] if payload is None else payload["path_maps"]
        self.archived_step = None
        if payload is not None:
            trainer.load_state_dict(payload)
        self.evaluate = SectionScore(
            trainer, None if payload is None else payload["evaluation"]
        )

    def train(self):
        trainer = self.trainer
        config = trainer.config
        total = config.train.total_steps
        start = trainer.completed_steps
        if not 0 <= start < total:
            raise ValueError("train.total_steps must exceed the completed steps.")
        self.root.mkdir(parents=True, exist_ok=False)
        save_yaml(self.root / "train.yaml", config)
        with (
            deferred_sigint() as stop,
            SummaryWriter(self.root / "tensorboard") as writer,
            tqdm(
                range(start, total),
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
                    metrics = trainer.step(step)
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
                    if self.archived_step != trainer.completed_steps:
                        self.archive()
                    self.save_weights()
                raise
        (self.root / DONE).touch()
        return self.root

    def save(self, done, writer):
        """Export and score every export_every_steps; checkpoint every
        checkpoint_every_steps; both at the last step."""
        train = self.trainer.config.train
        last = done == train.total_steps
        export = last or done % train.export_every_steps == 0
        if export:
            self.score(done, writer)
            writer.flush()
        if last or done % train.checkpoint_every_steps == 0:
            self.archive()
        if export:
            self.save_weights()

    def score(self, step, writer):
        scores = self.evaluate(self.trainer)
        if not scores:
            return
        write_metrics(
            writer,
            step,
            {f"evaluation/{name}": value for name, value in scores.items()},
        )
        teeth = "  ".join(
            f"{name} {scores[key]:.1f}"
            for name in AXIS_NAMES
            if scores.get(key := f"teeth_{name}") is not None
        )
        line = f"step {step:>7}  structure {scores['structure']:.3f}  teeth {teeth}"
        tqdm.write(paint(line, "dim"))

    def archive(self):
        trainer = self.trainer
        payload = {
            "format": FORMAT,
            "version": VERSION,
            "stage": trainer.config.stage,
            "step": trainer.completed_steps,
            "config": to_dict(trainer.config),
            "path_maps": self.path_maps,
            **trainer.state_dict(),
            "evaluation": self.evaluate.state_dict(),
        }
        save_checkpoint(payload, self.root, self.current_export())
        self.archived_step = trainer.completed_steps

    def save_weights(self):
        write_export(self.root / "generator.pt", self.current_export())

    def current_export(self):
        trainer = self.trainer
        return trainer.export_payload(trainer.completed_steps, trainer.ema.state_dict())


@contextmanager
def deferred_sigint():
    """Let the current step finish on Ctrl+C; a second one stops at once."""
    requested = Event()

    def interrupt(*_):
        if requested.is_set():
            raise KeyboardInterrupt
        requested.set()
        warning("Stopping after the current step; press Ctrl+C again to stop now.")

    in_main_thread = current_thread() is main_thread()
    if in_main_thread:
        previous = signal.signal(signal.SIGINT, interrupt)
    try:
        yield requested
    finally:
        if in_main_thread:
            signal.signal(signal.SIGINT, previous)
