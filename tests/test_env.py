from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from echelon.env import EnvConfig, VecInventoryEnv, generate_scenarios
from echelon.env.scenarios import WARMUP_DAYS


def run(
    cfg: EnvConfig, actions_fn: Callable[[VecInventoryEnv], np.ndarray], n: int = 4, seed: int = 3
) -> tuple[VecInventoryEnv, list[Any]]:
    env = VecInventoryEnv(cfg, n)
    env.reset(generate_scenarios(cfg, n, seed))
    out = []
    while not env.done:
        out.append(env.step(actions_fn(env)))
    return env, out


def test_observation_shape_and_finite() -> None:
    cfg = EnvConfig()
    env = VecInventoryEnv(cfg, 5)
    obs = env.reset(generate_scenarios(cfg, 5, 0))
    assert obs.shape == (5, cfg.obs_dim)
    assert np.isfinite(obs).all()


def test_same_scenarios_same_trajectory() -> None:
    cfg = EnvConfig()

    def policy(env: VecInventoryEnv) -> np.ndarray:
        return np.column_stack([env.last_demand.sum(axis=1), env.last_demand])

    _, a = run(cfg, policy)
    _, b = run(cfg, policy)
    assert all(np.array_equal(x[1], y[1]) for x, y in zip(a, b, strict=True))


def test_supplier_order_arrives_after_lead_time() -> None:
    cfg = EnvConfig(dc_capacity=10_000.0)
    env = VecInventoryEnv(cfg, 1)
    env.reset(generate_scenarios(cfg, 1, 0))
    zero = np.zeros((1, cfg.action_dim))
    # Drain the initial pipeline with no orders, then place one order and watch the DC stock.
    for _ in range(cfg.supplier_lead_time + 1):
        env.step(zero)
    before = env.dc_on_hand.copy()
    env.step(np.array([[50.0, 0.0, 0.0, 0.0]]))
    for _ in range(cfg.supplier_lead_time - 1):
        assert env.dc_on_hand[0] == pytest.approx(before[0])
        env.step(zero)
    assert env.dc_on_hand[0] == pytest.approx(before[0] + 50.0)


def test_stock_balance_and_reward_identity() -> None:
    """Total stock changes only by orders received and units sold, and the reward adds up from its parts."""
    cfg = EnvConfig()
    rng = np.random.default_rng(0)
    env = VecInventoryEnv(cfg, 8)
    env.reset(generate_scenarios(cfg, 8, 1))
    while not env.done:
        system_before = env.dc_position + env.store_position.sum(axis=1)
        dc_before, store_before = env.dc_on_hand.copy(), env.store_on_hand.copy()
        _, reward, costs, done, info = env.step(env.scale_action(rng.uniform(-1, 1, (8, cfg.action_dim))))
        q, s = info.action[:, 0], info.action[:, 1:]
        system_after = env.dc_position + env.store_position.sum(axis=1)
        np.testing.assert_allclose(system_after, system_before + q - info.sales.sum(axis=1), atol=1e-9)
        np.testing.assert_allclose(info.sales + info.lost, info.demand)
        assert (env.dc_on_hand >= -1e-9).all() and (env.store_on_hand >= -1e-9).all()
        if not done:
            dc_end = dc_before - s.sum(axis=1)
            store_end = store_before - info.sales
            expected = (
                cfg.price * info.sales.sum(axis=1)
                - cfg.unit_cost * q
                - cfg.ship_cost * s.sum(axis=1)
                - cfg.dc_holding_cost * dc_end
                - cfg.store_holding_cost * store_end.sum(axis=1)
            )
            np.testing.assert_allclose(reward, expected, rtol=1e-12, atol=1e-9)
        lost_part = (info.lost.sum(axis=1) - cfg.target_lost_rate * info.demand.sum(axis=1)) / cfg.total_base_demand
        np.testing.assert_allclose(costs[:, 0], lost_part)


def test_regime_multipliers_show_in_demand() -> None:
    cfg = EnvConfig()
    scen = generate_scenarios(cfg, 400, 7)
    d = scen.demand[:, WARMUP_DAYS:, 0]
    z = scen.regimes[:, WARMUP_DAYS:]
    low, high = d[z == 0].mean(), d[z == 2].mean()
    assert high / low == pytest.approx(1.5 / 0.7, rel=0.05)


def test_stress_overrides_keep_obs_size() -> None:
    cfg = EnvConfig().with_overrides(supplier_lead_time=6, store_lead_time=3)
    env = VecInventoryEnv(cfg, 2)
    assert env.reset(generate_scenarios(cfg, 2, 0)).shape[1] == EnvConfig().obs_dim
