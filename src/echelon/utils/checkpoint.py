"""Atomic checkpoints and a flag that turns Slurm's warning signal into a clean save-and-exit."""

from __future__ import annotations

import os
import signal
import tempfile
from pathlib import Path
from types import FrameType
from typing import Any

import torch


def save_checkpoint(state: dict[str, Any], path: str | Path) -> None:
    """Write to a temp file in the same folder, then rename, so a kill mid-write never corrupts the checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str | Path) -> dict[str, Any] | None:
    path = Path(path)
    if not path.exists():
        return None
    state: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
    return state


class PreemptionFlag:
    """Set when SIGUSR1 or SIGTERM arrives. Slurm sends SIGUSR1 before the time limit with ``--signal=B:USR1@180``."""

    def __init__(self) -> None:
        self.triggered = False
        for sig in (signal.SIGUSR1, signal.SIGTERM):
            signal.signal(sig, self._handler)

    def _handler(self, signum: int, frame: FrameType | None) -> None:
        self.triggered = True


REQUEUE_EXIT_CODE = 3  # the sbatch wrapper requeues the job when the trainer exits with this code
