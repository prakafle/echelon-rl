import numpy as np

from echelon.baselines import BaseStockPolicy, MPCPolicy, MyopicPolicy
from echelon.env import EnvConfig, VecInventoryEnv, generate_scenarios, is_feasible


def test_baselines_run_and_stay_feasible() -> None:
    cfg = EnvConfig()
    for policy in (MyopicPolicy(), BaseStockPolicy(), MPCPolicy(window=7)):
        env = VecInventoryEnv(cfg, 2)
        env.reset(generate_scenarios(cfg, 2, 0))
        for _ in range(10):
            proposed = policy.act(env)
            assert proposed.shape == (2, cfg.action_dim)
            assert np.isfinite(proposed).all()
            projected = env.project(proposed)
            assert is_feasible(cfg, projected, env.dc_on_hand, env.dc_position, env.store_position).all()
            env.step(proposed)


def test_mpc_lp_solves_and_respects_bounds() -> None:
    cfg = EnvConfig()
    mpc = MPCPolicy(window=14)
    env = VecInventoryEnv(cfg, 3)
    env.reset(generate_scenarios(cfg, 3, 5))
    for _ in range(20):
        a = mpc.act(env)
        assert (a[:, 0] <= cfg.supplier_capacity + 1e-6).all()
        assert (a >= -1e-7).all()
        env.step(a)
    assert mpc.n_fail == 0


def test_mpc_orders_more_when_forecast_is_higher() -> None:
    cfg = EnvConfig()
    env = VecInventoryEnv(cfg, 1)
    env.reset(generate_scenarios(cfg, 1, 2))
    low = MPCPolicy(kappa=0.0).act(env)[0, 0]
    env.level_slow = env.level_slow * 1.5
    high = MPCPolicy(kappa=0.0).act(env)[0, 0]
    assert high >= low
