import numpy as np

from echelon.env import EnvConfig, is_feasible, project_action


def random_state(cfg: EnvConfig, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dc_on_hand = rng.uniform(0, 200, n)
    dc_position = dc_on_hand + rng.uniform(0, 300, n)
    store_position = rng.uniform(0, 1.2, (n, cfg.n_stores)) * np.asarray(cfg.store_capacity)
    return dc_on_hand, dc_position, store_position


def test_projection_always_feasible() -> None:
    cfg = EnvConfig()
    rng = np.random.default_rng(0)
    state = random_state(cfg, 5000, rng)
    proposed = rng.normal(0, 150, (5000, cfg.action_dim))
    proposed[::17] = np.nan
    out = project_action(cfg, proposed, *state)
    assert is_feasible(cfg, out, *state).all()


def test_projection_leaves_feasible_actions_alone() -> None:
    cfg = EnvConfig()
    rng = np.random.default_rng(1)
    state = random_state(cfg, 2000, rng)
    once = project_action(cfg, rng.uniform(0, 100, (2000, cfg.action_dim)), *state)
    twice = project_action(cfg, once, *state)
    np.testing.assert_allclose(once, twice, atol=1e-12)


def test_shipments_scaled_proportionally_when_dc_short() -> None:
    cfg = EnvConfig()
    out = project_action(cfg, np.array([[0.0, 30.0, 20.0, 10.0]]), np.array([30.0]), np.array([30.0]), np.zeros((1, 3)))
    np.testing.assert_allclose(out[0, 1:], [15.0, 10.0, 5.0])
