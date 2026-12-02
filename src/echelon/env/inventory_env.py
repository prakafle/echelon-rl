"""Vectorized two-echelon inventory environment written as a constrained MDP.

Timeline of one day t (all N copies move in lockstep):

1. The state is observed after the morning arrivals.
2. The decision a_t = (q_t, s_1t, ..., s_Kt) is projected onto the feasible set. Shipments leave the DC at once.
   The supplier order arrives at the DC after L_0 days, shipments arrive at stores after L_1 days.
3. Store demand D_kt is drawn. Sales are min(on hand, demand). Unmet demand is lost.
4. Reward r_t = price * sales - unit_cost * q_t - ship_cost * sum(s) - holding costs.
   On the last day the stock left (on hand and in transit) is added back at salvage value.
5. Constraint costs
   c1_t = (lost_t - beta * demand_t) / mu,  average <= 0   (fill rate at least 1 - beta)
   c2_t = |q_t - q_{t-1}| / mu,             average <= d2  (smooth supplier orders)
   with mu the total base demand.
6. The next morning's arrivals are added and the next observation is built.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from echelon.env.config import EnvConfig
from echelon.env.projection import project_action
from echelon.env.scenarios import WARMUP_DAYS, ScenarioBatch, generate_scenarios


@dataclass
class StepInfo:
    action: np.ndarray  # projected action actually applied (N, 1 + K)
    demand: np.ndarray  # (N, K)
    sales: np.ndarray  # (N, K)
    lost: np.ndarray  # (N, K)
    regime: np.ndarray  # (N,)


class VecInventoryEnv:
    """N independent copies of the network, stepped together with numpy."""

    def __init__(self, cfg: EnvConfig, n_envs: int, seed: int = 0) -> None:
        self.cfg = cfg
        self.n_envs = n_envs
        self.rng = np.random.default_rng(seed)
        k = cfg.n_stores
        self.base = np.asarray(cfg.base_demand, dtype=np.float64)
        self.mu = cfg.total_base_demand
        # Physical action scale used by RL policies that act in [-1, 1].
        self.action_high = np.concatenate([[cfg.supplier_capacity], np.minimum(cfg.store_capacity, 4.0 * self.base)])
        self.t = 0
        self.scen: ScenarioBatch | None = None
        self.dc_on_hand = np.zeros(n_envs)
        self.store_on_hand = np.zeros((n_envs, k))
        self.dc_pipe = np.zeros((n_envs, cfg.max_supplier_lead_time))
        self.store_pipe = np.zeros((n_envs, k, cfg.max_store_lead_time))
        self.last_order = np.zeros(n_envs)
        self.last_demand = np.zeros((n_envs, k))
        self.level_fast = np.zeros((n_envs, k))
        self.level_slow = np.zeros((n_envs, k))
        self.level_var = np.zeros((n_envs, k))

    # ------------------------------------------------------------------ reset / state
    def reset(self, scenarios: ScenarioBatch | None = None) -> np.ndarray:
        if scenarios is None:
            scenarios = generate_scenarios(self.cfg, self.n_envs, int(self.rng.integers(0, 2**31 - 1)))
        if scenarios.size != self.n_envs:
            raise ValueError(f"scenario batch has {scenarios.size} rows, env has {self.n_envs}")
        self.scen = scenarios
        self.t = 0
        self.dc_on_hand = scenarios.dc_on_hand.copy()
        self.store_on_hand = scenarios.store_on_hand.copy()
        self.dc_pipe = scenarios.dc_pipeline.copy()
        self.store_pipe = scenarios.store_pipeline.copy()
        self.last_order = scenarios.last_order.copy()
        # Warm the demand-level estimates on the history before day 0 (deseasonalized demand).
        self.level_fast = np.tile(self.base, (self.n_envs, 1))
        self.level_slow = self.level_fast.copy()
        self.level_var = np.tile(self.base, (self.n_envs, 1))
        for day in range(WARMUP_DAYS):
            self._update_levels(scenarios.demand[:, day, :], day - WARMUP_DAYS)
        self.last_demand = scenarios.demand[:, WARMUP_DAYS - 1, :].copy()
        return self.observation()

    def _update_levels(self, demand: np.ndarray, t: int) -> None:
        deseason = demand / self.cfg.season(t)
        a_f, a_s = self.cfg.ewma_fast, self.cfg.ewma_slow
        err = deseason - self.level_slow
        self.level_fast = (1 - a_f) * self.level_fast + a_f * deseason
        self.level_slow = (1 - a_s) * self.level_slow + a_s * deseason
        self.level_var = (1 - a_s) * self.level_var + a_s * err**2

    @property
    def dc_position(self) -> np.ndarray:
        """DC inventory position: on hand plus in transit from the supplier."""
        return self.dc_on_hand + self.dc_pipe.sum(axis=1)

    @property
    def store_position(self) -> np.ndarray:
        return self.store_on_hand + self.store_pipe.sum(axis=2)

    @property
    def done(self) -> bool:
        return self.t >= self.cfg.horizon

    def observation(self) -> np.ndarray:
        cfg, mu, base = self.cfg, self.mu, self.base
        dow = 2.0 * np.pi * (self.t % 7) / 7.0
        n = self.n_envs
        parts = [
            self.dc_on_hand[:, None] / mu,
            self.store_on_hand / base,
            self.dc_pipe / mu,
            (self.store_pipe / base[None, :, None]).reshape(n, -1),
            self.last_demand / base,
            self.level_fast / base,
            self.level_slow / base,
            self.last_order[:, None] / mu,
            np.full((n, 1), np.sin(dow)),
            np.full((n, 1), np.cos(dow)),
            np.full((n, 1), self.t / cfg.horizon),
        ]
        return np.concatenate(parts, axis=1).astype(np.float32)

    # ------------------------------------------------------------------ actions
    def scale_action(self, unit_action: np.ndarray) -> np.ndarray:
        """Map a policy output in [-1, 1]^(1+K) to physical units."""
        u = np.clip(np.asarray(unit_action, dtype=np.float64), -1.0, 1.0)
        out: np.ndarray = 0.5 * (u + 1.0) * self.action_high[None, :]
        return out

    def project(self, proposed: np.ndarray) -> np.ndarray:
        return project_action(self.cfg, proposed, self.dc_on_hand, self.dc_position, self.store_position)

    # ------------------------------------------------------------------ dynamics
    def step(self, proposed: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, StepInfo]:
        """Apply a physical action. Returns (obs, reward, costs (N, 2), done, info)."""
        if self.scen is None:
            raise RuntimeError("call reset() first")
        if self.done:
            raise RuntimeError("episode is over, call reset()")
        cfg = self.cfg
        action = self.project(proposed)
        q, ship = action[:, 0], action[:, 1:]

        # Decisions: shipments leave the DC now, orders enter the pipelines.
        self.dc_on_hand = self.dc_on_hand - ship.sum(axis=1)
        self.dc_pipe[:, cfg.supplier_lead_time - 1] += q
        self.store_pipe[:, :, cfg.store_lead_time - 1] += ship

        # Demand and sales.
        demand = self.scen.demand[:, WARMUP_DAYS + self.t, :]
        sales = np.minimum(self.store_on_hand, demand)
        lost = demand - sales
        self.store_on_hand = self.store_on_hand - sales

        reward = (
            cfg.price * sales.sum(axis=1)
            - cfg.unit_cost * q
            - cfg.ship_cost * ship.sum(axis=1)
            - cfg.dc_holding_cost * self.dc_on_hand
            - cfg.store_holding_cost * self.store_on_hand.sum(axis=1)
        )
        costs = np.stack(
            [
                (lost.sum(axis=1) - cfg.target_lost_rate * demand.sum(axis=1)) / self.mu,
                np.abs(q - self.last_order) / self.mu,
            ],
            axis=1,
        )
        regime = self.scen.regimes[:, WARMUP_DAYS + self.t]

        # Bookkeeping for the next day.
        self._update_levels(demand, self.t)
        self.last_demand = demand.copy()
        self.last_order = q.copy()
        self.t += 1
        if self.done:
            leftover = self.dc_position + self.store_position.sum(axis=1)
            reward = reward + cfg.salvage_fraction * cfg.unit_cost * leftover
        else:
            self._receive()
        info = StepInfo(action=action, demand=demand, sales=sales, lost=lost, regime=regime)
        return self.observation(), reward, costs, self.done, info

    def _receive(self) -> None:
        self.dc_on_hand = self.dc_on_hand + self.dc_pipe[:, 0]
        self.dc_pipe = np.concatenate([self.dc_pipe[:, 1:], np.zeros((self.n_envs, 1))], axis=1)
        self.store_on_hand = self.store_on_hand + self.store_pipe[:, :, 0]
        self.store_pipe = np.concatenate(
            [self.store_pipe[:, :, 1:], np.zeros((self.n_envs, self.cfg.n_stores, 1))], axis=2
        )
