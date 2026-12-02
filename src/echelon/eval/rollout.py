"""Run a policy on a fixed batch of scenarios and collect per-episode metrics."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from echelon.baselines.heuristics import Policy
from echelon.env.config import EnvConfig
from echelon.env.inventory_env import VecInventoryEnv
from echelon.env.scenarios import ScenarioBatch, generate_scenarios

METRIC_KEYS = (
    "profit",
    "fill_rate",
    "c1_service",
    "c2_smooth",
    "feasible",
    "violation",
    "mean_order",
    "projected_frac",
)


@dataclass
class EpisodeMetrics:
    """One value per episode for every metric in METRIC_KEYS."""

    profit: np.ndarray
    fill_rate: np.ndarray
    c1_service: np.ndarray  # average per-step c1, constraint is <= 0
    c2_smooth: np.ndarray  # average per-step c2, constraint is <= max_order_change
    feasible: np.ndarray  # both constraints met in this episode (0/1)
    violation: np.ndarray  # sum of positive parts of (J_k - d_k)
    mean_order: np.ndarray
    projected_frac: np.ndarray  # share of decisions the projection had to change

    def as_dict(self) -> dict[str, np.ndarray]:
        return {k: getattr(self, k) for k in METRIC_KEYS}

    @classmethod
    def concat(cls, parts: list[EpisodeMetrics]) -> EpisodeMetrics:
        return cls(**{k: np.concatenate([getattr(p, k) for p in parts]) for k in METRIC_KEYS})


def rollout(policy: Policy, cfg: EnvConfig, scenarios: ScenarioBatch, batch_size: int = 256) -> EpisodeMetrics:
    parts = []
    for start in range(0, scenarios.size, batch_size):
        sub = scenarios.subset(slice(start, min(start + batch_size, scenarios.size)))
        parts.append(_rollout_batch(policy, cfg, sub))
    return EpisodeMetrics.concat(parts)


def _rollout_batch(policy: Policy, cfg: EnvConfig, scen: ScenarioBatch) -> EpisodeMetrics:
    n = scen.size
    env = VecInventoryEnv(cfg, n)
    env.reset(scen)
    profit = np.zeros(n)
    costs = np.zeros((n, cfg.n_constraints))
    demand = np.zeros(n)
    lost = np.zeros(n)
    orders = np.zeros(n)
    projected = np.zeros(n)
    while not env.done:
        proposed = policy.act(env)
        _, reward, cost, _, info = env.step(proposed)
        profit += reward
        costs += cost
        demand += info.demand.sum(axis=1)
        lost += info.lost.sum(axis=1)
        orders += info.action[:, 0]
        projected += (np.abs(info.action - np.maximum(proposed, 0.0)) > 1e-6).any(axis=1)
    j = costs / cfg.horizon
    excess = np.maximum(0.0, j - cfg.constraint_thresholds[None, :])
    return EpisodeMetrics(
        profit=profit,
        fill_rate=1.0 - lost / np.maximum(demand, 1.0),
        c1_service=j[:, 0],
        c2_smooth=j[:, 1],
        feasible=(excess.sum(axis=1) <= 1e-12).astype(np.float64),
        violation=excess.sum(axis=1),
        mean_order=orders / cfg.horizon,
        projected_frac=projected / cfg.horizon,
    )


def measure_latency(policy: Policy, cfg: EnvConfig, n_decisions: int = 300, seed: int = 0) -> dict[str, float]:
    """Wall-clock time of one decision for a single network (batch size 1), in milliseconds."""
    env = VecInventoryEnv(cfg, 1)
    env.reset(generate_scenarios(cfg, 1, seed))
    times: list[float] = []
    for _ in range(n_decisions):
        if env.done:
            env.reset(generate_scenarios(cfg, 1, seed + len(times)))
        t0 = time.perf_counter()
        action = policy.act(env)
        times.append((time.perf_counter() - t0) * 1000.0)
        env.step(action)
    arr = np.asarray(times[10:])  # skip warm-up calls
    return {"latency_ms_median": float(np.median(arr)), "latency_ms_p95": float(np.percentile(arr, 95))}
