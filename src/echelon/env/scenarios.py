"""Exogenous randomness (demand paths and starting states), generated up front.

Demand does not depend on the decisions (unmet demand is lost), so a batch of scenarios can be drawn once and
replayed for every policy. Evaluating all methods on the same scenarios (common random numbers) makes paired
statistical comparisons possible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from echelon.env.config import EnvConfig

WARMUP_DAYS = 14  # demand history shown before t = 0 so the demand-level estimates start warm


@dataclass
class ScenarioBatch:
    demand: np.ndarray  # (N, WARMUP_DAYS + T, K) integer demand, warm-up days first
    regimes: np.ndarray  # (N, WARMUP_DAYS + T) hidden regime index
    dc_on_hand: np.ndarray  # (N,)
    store_on_hand: np.ndarray  # (N, K)
    dc_pipeline: np.ndarray  # (N, max_supplier_lead_time)
    store_pipeline: np.ndarray  # (N, K, max_store_lead_time)
    last_order: np.ndarray  # (N,)

    @property
    def size(self) -> int:
        return int(self.demand.shape[0])

    def subset(self, idx: np.ndarray | slice) -> ScenarioBatch:
        return ScenarioBatch(
            demand=self.demand[idx],
            regimes=self.regimes[idx],
            dc_on_hand=self.dc_on_hand[idx],
            store_on_hand=self.store_on_hand[idx],
            dc_pipeline=self.dc_pipeline[idx],
            store_pipeline=self.store_pipeline[idx],
            last_order=self.last_order[idx],
        )


def sample_regimes(cfg: EnvConfig, n: int, length: int, rng: np.random.Generator) -> np.ndarray:
    trans = cfg.transition_matrix()
    cum = np.cumsum(trans, axis=1)
    z = np.empty((n, length), dtype=np.int64)
    z[:, 0] = rng.integers(0, cfg.n_regimes, size=n)
    u = rng.random((n, length))
    for t in range(1, length):
        z[:, t] = (u[:, t][:, None] > cum[z[:, t - 1]]).sum(axis=1)
    return np.minimum(z, cfg.n_regimes - 1)


def demand_means(cfg: EnvConfig, regimes: np.ndarray, spikes: np.ndarray) -> np.ndarray:
    """Mean demand (N, L, K) given regimes (N, L) and spike multipliers (N, L)."""
    length = regimes.shape[1]
    t = np.arange(length) - WARMUP_DAYS
    season = cfg.season(t)  # (L,)
    mult = np.asarray(cfg.regime_multipliers)[regimes] * season[None, :] * spikes
    out: np.ndarray = mult[:, :, None] * np.asarray(cfg.base_demand)[None, None, :]
    return out


def sample_spikes(cfg: EnvConfig, n: int, length: int, rng: np.random.Generator) -> np.ndarray:
    spikes = np.ones((n, length))
    if cfg.spike_prob <= 0.0 or cfg.spike_multiplier == 1.0:
        return spikes
    starts = rng.random((n, length)) < cfg.spike_prob
    for i, t0 in zip(*np.nonzero(starts), strict=True):
        spikes[i, t0 : t0 + cfg.spike_length] = cfg.spike_multiplier
    return spikes


def generate_scenarios(cfg: EnvConfig, n: int, seed: int) -> ScenarioBatch:
    rng = np.random.default_rng(seed)
    length = WARMUP_DAYS + cfg.horizon
    regimes = sample_regimes(cfg, n, length, rng)
    spikes = sample_spikes(cfg, n, length, rng)
    mean = demand_means(cfg, regimes, spikes)
    r = cfg.dispersion
    demand = rng.negative_binomial(r, r / (r + mean)).astype(np.float64)

    k = cfg.n_stores
    base = np.asarray(cfg.base_demand)
    total = cfg.total_base_demand
    jitter_dc = rng.uniform(0.5, 1.5, size=n)
    jitter_st = rng.uniform(0.5, 1.5, size=(n, k))
    dc_on_hand = total * 2.0 * jitter_dc
    store_on_hand = base[None, :] * 2.0 * jitter_st
    dc_pipeline = np.zeros((n, cfg.max_supplier_lead_time))
    dc_pipeline[:, : cfg.supplier_lead_time - 1] = total
    store_pipeline = np.zeros((n, k, cfg.max_store_lead_time))
    store_pipeline[:, :, : cfg.store_lead_time - 1] = base[None, :, None]
    last_order = np.full(n, total)
    return ScenarioBatch(demand, regimes, dc_on_hand, store_on_hand, dc_pipeline, store_pipeline, last_order)
