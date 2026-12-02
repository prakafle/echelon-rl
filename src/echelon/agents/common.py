"""Pieces shared by the RL agents: networks, observation normalizer, Lagrange multipliers, policy wrapper."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn

from echelon.env.inventory_env import VecInventoryEnv


def mlp(in_dim: int, out_dim: int, hidden: int, n_layers: int = 2, act: type[nn.Module] = nn.Tanh) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for _ in range(n_layers):
        layers += [nn.Linear(d, hidden), act()]
        d = hidden
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class RunningNormalizer:
    """Running mean and variance of observations (Chan et al. parallel update). Can be frozen."""

    def __init__(self, dim: int, clip: float = 10.0) -> None:
        self.mean = np.zeros(dim)
        self.var = np.ones(dim)
        self.count = 1e-4
        self.clip = clip
        self.frozen = False

    def update(self, x: np.ndarray) -> None:
        if self.frozen:
            return
        x = x.reshape(-1, self.mean.shape[0]).astype(np.float64)
        b_mean, b_var, b_n = x.mean(axis=0), x.var(axis=0), x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_n
        self.mean = self.mean + delta * b_n / tot
        m2 = self.var * self.count + b_var * b_n + delta**2 * self.count * b_n / tot
        self.var = m2 / tot
        self.count = tot

    def __call__(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(z, -self.clip, self.clip).astype(np.float32)

    def state_dict(self) -> dict[str, Any]:
        return {"mean": self.mean, "var": self.var, "count": self.count, "frozen": self.frozen}

    def load_state_dict(self, s: dict[str, Any]) -> None:
        self.mean, self.var, self.count, self.frozen = s["mean"], s["var"], s["count"], s["frozen"]


@dataclass
class LagrangeConfig:
    """How constraints enter training.

    mode = "dual": projected dual ascent, lambda_k <- clip(lambda_k + lr (J_k - (d_k - margin_k)), 0, max)
    mode = "fixed": lambda stays at ``init`` (a hand-set penalty, ablation)
    mode = "off": lambda = 0 (unconstrained, ablation)
    """

    mode: str = "dual"
    lr: float = 0.5
    init: list[float] = field(default_factory=lambda: [0.0, 0.0])
    max_value: float = 100.0
    margin: list[float] = field(default_factory=lambda: [0.005, 0.01])


class LagrangeMultipliers:
    def __init__(self, cfg: LagrangeConfig, thresholds: np.ndarray) -> None:
        if cfg.mode not in ("dual", "fixed", "off"):
            raise ValueError(f"unknown lagrange mode {cfg.mode}")
        self.cfg = cfg
        self.target = np.asarray(thresholds, dtype=np.float64) - np.asarray(cfg.margin, dtype=np.float64)
        init = np.zeros_like(self.target) if cfg.mode == "off" else np.asarray(cfg.init, dtype=np.float64)
        self.value = init.copy()

    def update(self, j_hat: np.ndarray) -> np.ndarray:
        if self.cfg.mode == "dual":
            self.value = np.clip(self.value + self.cfg.lr * (np.asarray(j_hat) - self.target), 0.0, self.cfg.max_value)
        return self.value


class TorchPolicy:
    """Wraps a deterministic actor so the evaluator can call it like any baseline."""

    def __init__(self, name: str, actor: Callable[[torch.Tensor], torch.Tensor], normalizer: RunningNormalizer) -> None:
        self.name = name
        self.actor = actor
        self.normalizer = normalizer

    @torch.no_grad()
    def act(self, env: VecInventoryEnv) -> np.ndarray:
        obs = torch.as_tensor(self.normalizer(env.observation()))
        unit = self.actor(obs).cpu().numpy()
        return env.scale_action(unit)


def selection_score(val: dict[str, float], max_order_change: float) -> float:
    """Rank checkpoints on validation scenarios with the same rule used to tune the baselines.

    A checkpoint whose average constraint values meet both thresholds scores its average profit. One that does not
    scores below every feasible one, ordered by how much it violates them.
    """
    violation = max(0.0, val["val_c1"]) + max(0.0, val["val_c2"] - max_order_change)
    return val["val_profit"] if violation <= 0.0 else -1e9 * (1.0 + violation)
