"""Deterministic seeding."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True) -> np.random.Generator:
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002  (legacy global state, set for third-party code)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    return np.random.default_rng(seed)


def set_threads(n: int | None = None) -> int:
    """Pin torch to the thread count Slurm gave us (or the env var), default 1."""
    if n is None:
        n = int(os.environ.get("OMP_NUM_THREADS", os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    torch.set_num_threads(max(1, n))
    return n
