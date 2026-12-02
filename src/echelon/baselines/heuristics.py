"""Domain heuristics: myopic replenishment and a forecast-driven echelon base-stock policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from echelon.env.inventory_env import VecInventoryEnv


class Policy(Protocol):
    """Anything that maps the current state of a vectorized env to physical actions (N, 1 + K)."""

    name: str

    def act(self, env: VecInventoryEnv) -> np.ndarray: ...


@dataclass
class MyopicPolicy:
    """Reorder what was sold yesterday: q_t = total demand yesterday, s_kt = demand at store k yesterday."""

    name: str = "myopic"

    def act(self, env: VecInventoryEnv) -> np.ndarray:
        d = env.last_demand
        return np.column_stack([d.sum(axis=1), d])


@dataclass
class BaseStockPolicy:
    """Echelon base-stock with a demand-level forecast, safety factors and order smoothing.

    Store k ships up to S_k = l_k (L1 + 1) + z_store sigma_k sqrt(L1 + 1).
    The DC orders up to an echelon target S_0 = l (L0 + L1 + 1) + z_dc sigma sqrt(L0 + L1 + 1), compared with the
    echelon inventory position (DC and all stores, on hand and in transit). The raw order is then smoothed,
    q_t = q_{t-1} + omega (q_raw - q_{t-1}), which trades a little service for much calmer supplier orders.
    l is the deseasonalized slow EWMA of demand times the known weekly season, sigma its EWMA spread.
    """

    z_store: float = 1.5
    z_dc: float = 1.5
    omega: float = 1.0
    name: str = "base_stock"

    def act(self, env: VecInventoryEnv) -> np.ndarray:
        cfg = env.cfg
        l0, l1 = cfg.supplier_lead_time, cfg.store_lead_time
        season_store = cfg.season(np.arange(env.t, env.t + l1 + 1)).mean()
        season_dc = cfg.season(np.arange(env.t, env.t + l0 + l1 + 1)).mean()
        level = env.level_slow
        sigma = np.sqrt(np.maximum(env.level_var, 1e-9))

        target_store = level * season_store * (l1 + 1) + self.z_store * sigma * np.sqrt(l1 + 1)
        ship = np.maximum(0.0, target_store - env.store_position)

        echelon_position = env.dc_position + env.store_position.sum(axis=1)
        target_dc = level.sum(axis=1) * season_dc * (l0 + l1 + 1) + self.z_dc * np.sqrt(
            (sigma**2).sum(axis=1)
        ) * np.sqrt(l0 + l1 + 1)
        raw = np.maximum(0.0, target_dc - echelon_position)
        q = env.last_order + self.omega * (raw - env.last_order)
        return np.column_stack([np.maximum(q, 0.0), ship])
