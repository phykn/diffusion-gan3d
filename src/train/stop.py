"""Stopping a training run between two steps."""

import os
import signal
from contextlib import contextmanager, suppress
from threading import Event, current_thread, main_thread

from src.console import warning


@contextmanager
def deferred_stop():
    """Let the current step finish on Ctrl+C, a termination request or a closed
    terminal; a second Ctrl+C stops at once. Yields the Event that such a
    request sets."""
    requested = Event()

    def stop(number, _):
        if number == signal.SIGINT and requested.is_set():
            raise KeyboardInterrupt
        if not requested.is_set():
            again = (
                "; press Ctrl+C again to stop now" if number == signal.SIGINT else ""
            )
            with suppress(OSError):
                warning(f"Stopping after the current step{again}.")
        if number != signal.SIGINT:
            # The terminal or parent may be gone, and writing to it would fail
            # before the checkpoint is saved.
            _silence_output()
        requested.set()

    names = ("SIGINT", "SIGTERM", "SIGHUP")  # Windows has no SIGHUP.
    numbers = [getattr(signal, name) for name in names if hasattr(signal, name)]
    previous = {}
    if current_thread() is main_thread():
        for number in numbers:
            previous[number] = signal.signal(number, stop)
        hangup = getattr(signal, "SIGHUP", None)
        if previous.get(hangup) == signal.SIG_IGN:
            # Started with nohup, which must outlive its terminal.
            signal.signal(hangup, previous.pop(hangup))
    try:
        yield requested
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def _silence_output():
    null = os.open(os.devnull, os.O_WRONLY)
    for descriptor in (1, 2):
        os.dup2(null, descriptor)
    os.close(null)
