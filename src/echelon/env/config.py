"""Parameters of the two-echelon inventory CMDP."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EnvConfig:
    """All physical, economic and constraint parameters of the network.

    One distribution center (DC) buys from a supplier and ships to ``n_stores`` stores.
    Demand at each store follows a negative binomial law whose mean is
    ``base_demand[k] * season(t) * regime_multiplier[z_t]`` where ``z_t`` is a hidden,
    sticky Markov regime.
    """

    # Network and horizon
    n_stores: int = 3
    horizon: int = 112  # days per episode (16 weeks)
    base_demand: tuple[float, ...] = (20.0, 14.0, 8.0)

    # Demand process
    season_amplitude: float = 0.2  # weekly cycle, 1 + A sin(2 pi t / 7)
    regime_multipliers: tuple[float, ...] = (0.7, 1.0, 1.5)
    regime_stay_prob: float = 0.95
    dispersion: float = 10.0  # negative binomial r, var = m + m^2 / r
    spike_prob: float = 0.0  # stress test: chance per day that a demand surge starts
    spike_multiplier: float = 1.0
    spike_length: int = 5

    # Lead times (days)
    supplier_lead_time: int = 4
    store_lead_time: int = 2
    max_supplier_lead_time: int = 8  # observation slots, fixes the obs size across stress tests
    max_store_lead_time: int = 3

    # Capacities (hard, enforced by projection)
    supplier_capacity: float = 90.0  # max units ordered per day
    dc_capacity: float = 400.0  # max DC inventory position (on hand + in transit)
    store_capacity: tuple[float, ...] = (120.0, 90.0, 60.0)  # max store inventory position

    # Economics (per unit)
    price: float = 10.0
    unit_cost: float = 5.0
    ship_cost: float = 0.5
    dc_holding_cost: float = 0.05
    store_holding_cost: float = 0.10
    salvage_fraction: float = 1.0  # leftover stock valued at this fraction of unit_cost at the end

    # Constraints, as long-run averages of per-step costs
    # c1: lost sales minus target_lost_rate * demand, normalized by total base demand. d1 = 0 means fill rate >= 95%.
    target_lost_rate: float = 0.05
    # c2: |q_t - q_{t-1}| / total base demand (order smoothness, limits the bullwhip effect on the supplier).
    max_order_change: float = 0.20

    # Observation smoothing for demand level estimates
    ewma_fast: float = 0.5
    ewma_slow: float = 0.1

    def __post_init__(self) -> None:
        if len(self.base_demand) != self.n_stores or len(self.store_capacity) != self.n_stores:
            raise ValueError("base_demand and store_capacity need one entry per store")
        if not 1 <= self.supplier_lead_time <= self.max_supplier_lead_time:
            raise ValueError("supplier_lead_time must be in [1, max_supplier_lead_time]")
        if not 1 <= self.store_lead_time <= self.max_store_lead_time:
            raise ValueError("store_lead_time must be in [1, max_store_lead_time]")

    # Derived quantities
    @property
    def n_regimes(self) -> int:
        return len(self.regime_multipliers)

    @property
    def total_base_demand(self) -> float:
        return float(sum(self.base_demand))

    @property
    def action_dim(self) -> int:
        return 1 + self.n_stores

    @property
    def obs_dim(self) -> int:
        k = self.n_stores
        # inventories, DC pipeline, store pipelines, last demand, fast/slow EWMA, last order, dow sin/cos, time
        return 1 + k + self.max_supplier_lead_time + k * self.max_store_lead_time + 3 * k + 1 + 2 + 1

    @property
    def constraint_thresholds(self) -> np.ndarray:
        return np.array([0.0, self.max_order_change])

    @property
    def n_constraints(self) -> int:
        return 2

    def transition_matrix(self) -> np.ndarray:
        n = self.n_regimes
        off = (1.0 - self.regime_stay_prob) / (n - 1)
        mat = np.full((n, n), off)
        np.fill_diagonal(mat, self.regime_stay_prob)
        return mat

    def season(self, t: np.ndarray | int) -> np.ndarray:
        return 1.0 + self.season_amplitude * np.sin(2.0 * np.pi * np.asarray(t, dtype=float) / 7.0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> EnvConfig:
        data = dict(data or {})
        names = {f.name for f in fields(cls)}
        unknown = set(data) - names
        if unknown:
            raise KeyError(f"unknown env config keys: {sorted(unknown)}")
        for key, value in list(data.items()):
            if isinstance(value, list):
                data[key] = tuple(value)
        return cls(**data)

    def with_overrides(self, **kwargs: Any) -> EnvConfig:
        for key, value in list(kwargs.items()):
            if isinstance(value, list):
                kwargs[key] = tuple(value)
        return replace(self, **kwargs)


@dataclass(frozen=True)
class StressTest:
    """A named out-of-distribution change to the nominal environment."""

    name: str
    description: str
    overrides: dict[str, Any] = field(default_factory=dict)

    def apply(self, cfg: EnvConfig) -> EnvConfig:
        return cfg.with_overrides(**self.overrides)
