"""Rolling-horizon model predictive control with a linear program (HiGHS through scipy).

Every day, for every network copy, the controller solves

    max   sum_h  p x_h - c q_h - c_s 1's_h - h_0 I0_h - h_s 1'I_h  + v (stock left at the end of the window)
          - M_1 sigma_1 - M_2 sigma_2
    s.t.  I0_h = I0_{h-1} + a0_h + q_{h-L0} - 1's_h                (DC balance)
          I_kh = I_k,h-1 + a_kh + s_k,h-L1 - x_kh                   (store balance)
          0 <= x_kh <= dhat_kh                                      (sales at most the forecast)
          sum (dhat - x) <= beta sum dhat + sigma_1                 (fill-rate budget, softened by a slack)
          u_h >= |q_h - q_{h-1}|,  sum u_h <= eta d2 mu H + sigma_2  (order smoothness budget)
          0 <= q_h <= Q_max,  0 <= I_kh <= C_k,  I0_h >= 0

over a window of H days, applies only the first day's decision and repeats the next day. dhat is a point forecast
(deseasonalized demand level times the known weekly season), inflated by (1 + kappa). kappa and eta are tuned on
training scenarios. The decision then passes through the same projection as every other policy.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from echelon.env.config import EnvConfig
from echelon.env.inventory_env import VecInventoryEnv


@dataclass
class _LPStructure:
    n_vars: int
    a_eq: sparse.csr_matrix
    a_ub: sparse.csr_matrix
    idx_q: np.ndarray  # (H,)
    idx_s: np.ndarray  # (H, K)
    idx_x: np.ndarray  # (H, K)
    idx_i0: np.ndarray  # (H,)
    idx_i: np.ndarray  # (H, K)
    idx_u: np.ndarray  # (H,)
    idx_sig: np.ndarray  # (2,)


def _build_structure(cfg: EnvConfig, horizon: int) -> _LPStructure:
    k, h_len = cfg.n_stores, horizon
    l0, l1 = cfg.supplier_lead_time, cfg.store_lead_time
    per = 3 + 3 * k
    base = np.arange(h_len) * per
    idx_q = base
    idx_s = base[:, None] + 1 + np.arange(k)[None, :]
    idx_x = base[:, None] + 1 + k + np.arange(k)[None, :]
    idx_i0 = base + 1 + 2 * k
    idx_i = base[:, None] + 2 + 2 * k + np.arange(k)[None, :]
    idx_u = base + 2 + 3 * k
    idx_sig = h_len * per + np.arange(2)
    n_vars = h_len * per + 2

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    def put(r: int, c: int, v: float) -> None:
        rows.append(r)
        cols.append(c)
        vals.append(v)

    r = 0
    for h in range(h_len):  # DC balance
        put(r, int(idx_i0[h]), 1.0)
        if h > 0:
            put(r, int(idx_i0[h - 1]), -1.0)
        for j in range(k):
            put(r, int(idx_s[h, j]), 1.0)
        if h - l0 >= 0:
            put(r, int(idx_q[h - l0]), -1.0)
        r += 1
    for h in range(h_len):  # store balances
        for j in range(k):
            put(r, int(idx_i[h, j]), 1.0)
            if h > 0:
                put(r, int(idx_i[h - 1, j]), -1.0)
            put(r, int(idx_x[h, j]), 1.0)
            if h - l1 >= 0:
                put(r, int(idx_s[h - l1, j]), -1.0)
            r += 1
    a_eq = sparse.csr_matrix((vals, (rows, cols)), shape=(r, n_vars))

    rows, cols, vals = [], [], []
    r = 0
    for h in range(h_len):  # u_h >= q_h - q_{h-1} and u_h >= q_{h-1} - q_h
        for sign in (1.0, -1.0):
            put(r, int(idx_q[h]), sign)
            if h > 0:
                put(r, int(idx_q[h - 1]), -sign)
            put(r, int(idx_u[h]), -1.0)
            r += 1
    for j in idx_x.ravel().tolist():  # fill-rate budget: -sum x - sigma_1 <= beta sum dhat - sum dhat
        put(r, int(j), -1.0)
    put(r, int(idx_sig[0]), -1.0)
    r += 1
    for j in idx_u.tolist():  # smoothness budget
        put(r, int(j), 1.0)
    put(r, int(idx_sig[1]), -1.0)
    r += 1
    a_ub = sparse.csr_matrix((vals, (rows, cols)), shape=(r, n_vars))
    return _LPStructure(n_vars, a_eq, a_ub, idx_q, idx_s, idx_x, idx_i0, idx_i, idx_u, idx_sig)


@dataclass
class MPCPolicy:
    """Rolling-horizon LP controller with a point forecast. See the module docstring for the model."""

    window: int = 14
    kappa: float = 0.15  # forecast inflation (safety margin on demand)
    eta: float = 1.0  # fraction of the smoothness budget the planner allows itself
    terminal_value_frac: float = 0.8  # value of stock left at the end of a window that does not reach the horizon
    name: str = "mpc_lp"
    _cache: dict[int, _LPStructure] = field(default_factory=dict, repr=False)
    n_fail: int = 0

    def _structure(self, cfg: EnvConfig, horizon: int) -> _LPStructure:
        if horizon not in self._cache:
            self._cache[horizon] = _build_structure(cfg, horizon)
        return self._cache[horizon]

    def forecast(self, env: VecInventoryEnv, horizon: int) -> np.ndarray:
        """Point forecast (N, H, K): slow deseasonalized level times the known season, times (1 + kappa)."""
        season = env.cfg.season(np.arange(env.t, env.t + horizon))
        out: np.ndarray = env.level_slow[:, None, :] * season[None, :, None] * (1.0 + self.kappa)
        return out

    def act(self, env: VecInventoryEnv) -> np.ndarray:
        cfg = env.cfg
        horizon = min(self.window, cfg.horizon - env.t)
        reaches_end = env.t + horizon >= cfg.horizon
        st = self._structure(cfg, horizon)
        dhat = self.forecast(env, horizon)
        out = np.zeros((env.n_envs, cfg.action_dim))
        for n in range(env.n_envs):
            out[n] = self._solve_one(env, n, st, dhat[n], horizon, reaches_end)
        return out

    def _solve_one(
        self,
        env: VecInventoryEnv,
        n: int,
        st: _LPStructure,
        dhat: np.ndarray,
        horizon: int,
        reaches_end: bool,
    ) -> np.ndarray:
        cfg = env.cfg
        k = cfg.n_stores
        l0, l1 = cfg.supplier_lead_time, cfg.store_lead_time
        v = cfg.salvage_fraction * cfg.unit_cost if reaches_end else self.terminal_value_frac * cfg.unit_cost

        c = np.zeros(st.n_vars)
        c[st.idx_q] = cfg.unit_cost
        c[st.idx_s] = cfg.ship_cost
        c[st.idx_x] = -cfg.price
        c[st.idx_i0] = cfg.dc_holding_cost
        c[st.idx_i] = cfg.store_holding_cost
        c[st.idx_sig[0]] = 2.0 * cfg.price
        c[st.idx_sig[1]] = 2.0 * cfg.unit_cost
        # Value of stock at the end of the window (on hand plus orders and shipments still in transit).
        c[st.idx_i0[-1]] -= v
        c[st.idx_i[-1]] -= v
        for h in range(horizon):
            if h + l0 > horizon - 1:
                c[st.idx_q[h]] -= v
            if h + l1 > horizon - 1:
                c[st.idx_s[h]] -= v

        b_eq = np.zeros(st.a_eq.shape[0])
        dc_pipe, st_pipe = env.dc_pipe[n], env.store_pipe[n]
        b_eq[0] = env.dc_on_hand[n]
        for h in range(1, horizon):
            b_eq[h] = dc_pipe[h - 1] if h - 1 < dc_pipe.shape[0] else 0.0
        for h in range(horizon):
            for j in range(k):
                row = horizon + h * k + j
                if h == 0:
                    b_eq[row] = env.store_on_hand[n, j]
                elif h - 1 < st_pipe.shape[1]:
                    b_eq[row] = st_pipe[j, h - 1]

        b_ub = np.zeros(st.a_ub.shape[0])
        q_prev = env.last_order[n]
        b_ub[0] = q_prev  # q_0 - u_0 <= q_{-1}
        b_ub[1] = -q_prev  # -q_0 - u_0 <= -q_{-1}
        total_d = dhat.sum()
        b_ub[2 * horizon] = cfg.target_lost_rate * total_d - total_d
        b_ub[2 * horizon + 1] = self.eta * cfg.max_order_change * env.mu * horizon

        lb = np.zeros(st.n_vars)
        ub = np.full(st.n_vars, np.inf)
        ub[st.idx_q] = cfg.supplier_capacity
        ub[st.idx_x] = dhat
        # Store capacity, loosened if a stress test leaves a store above it at the start.
        ub[st.idx_i] = np.maximum(np.asarray(cfg.store_capacity), env.store_position[n])[None, :]
        res = linprog(
            c,
            A_ub=st.a_ub,
            b_ub=b_ub,
            A_eq=st.a_eq,
            b_eq=b_eq,
            bounds=np.column_stack([lb, ub]),
            method="highs",
        )
        if res.status != 0 or res.x is None:
            self.n_fail += 1
            return np.concatenate([[q_prev], np.zeros(k)])
        x = res.x
        return np.concatenate([[x[st.idx_q[0]]], x[st.idx_s[0]]])
