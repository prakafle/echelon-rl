from pathlib import Path

import numpy as np
import pytest

from echelon.agents.common import LagrangeConfig, LagrangeMultipliers, RunningNormalizer, selection_score
from echelon.agents.ppo_lagrangian import PPOConfig, PPOLagrangian, gae
from echelon.agents.sac_lagrangian import SACConfig, SACLagrangian
from echelon.env import EnvConfig


def test_gae_matches_discounted_return_when_lambda_is_one() -> None:
    rew = np.array([[1.0], [2.0], [3.0]])
    val = np.zeros_like(rew)
    _adv, ret = gae(rew, val, gamma=0.5, lam=1.0)
    np.testing.assert_allclose(ret[:, 0], [1 + 0.5 * 2 + 0.25 * 3, 2 + 0.5 * 3, 3])


def test_dual_ascent_direction_and_clipping() -> None:
    lam = LagrangeMultipliers(
        LagrangeConfig(mode="dual", lr=1.0, init=[0.0, 0.0], margin=[0.0, 0.0]), np.array([0.0, 0.2])
    )
    lam.update(np.array([0.1, 0.1]))  # first violated, second satisfied
    np.testing.assert_allclose(lam.value, [0.1, 0.0])
    lam.update(np.array([-0.5, 0.1]))
    np.testing.assert_allclose(lam.value, [0.0, 0.0])


def test_off_and_fixed_modes() -> None:
    off = LagrangeMultipliers(LagrangeConfig(mode="off", init=[3.0, 3.0]), np.zeros(2))
    fixed = LagrangeMultipliers(LagrangeConfig(mode="fixed", init=[1.0, 2.0]), np.zeros(2))
    off.update(np.ones(2))
    fixed.update(np.ones(2))
    np.testing.assert_allclose(off.value, 0.0)
    np.testing.assert_allclose(fixed.value, [1.0, 2.0])


def test_selection_prefers_feasible() -> None:
    feasible = {"val_profit": 100.0, "val_c1": -0.01, "val_c2": 0.1}
    richer_but_violating = {"val_profit": 1e6, "val_c1": 0.01, "val_c2": 0.1}
    assert selection_score(feasible, 0.2) > selection_score(richer_but_violating, 0.2)


def test_normalizer_matches_numpy() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(3, 2, (1000, 4))
    norm = RunningNormalizer(4)
    for chunk in np.array_split(x, 7):
        norm.update(chunk)
    np.testing.assert_allclose(norm.mean, x.mean(axis=0), rtol=1e-6)
    np.testing.assert_allclose(norm.var, x.var(axis=0), rtol=1e-4)


def test_ppo_resume_continues_from_checkpoint(tmp_path: Path) -> None:
    cfg = EnvConfig()

    def small(total: int) -> PPOConfig:
        return PPOConfig(n_envs=4, minibatch=128, eval_every=1, eval_episodes=4, ckpt_every=1, total_steps=total)

    agent = PPOLagrangian(cfg, small(4 * 112 * 2), 0, tmp_path)
    assert agent.train() == 0
    assert (tmp_path / "policy_best.pt").exists()
    more = PPOLagrangian(cfg, small(4 * 112 * 3), 0, tmp_path)
    (tmp_path / "DONE").unlink()
    assert more.train(resume=True) == 0
    rows = (tmp_path / "train_log.csv").read_text().strip().splitlines()
    assert len(rows) == 1 + 3  # header plus iterations 1, 2 and the resumed 3


@pytest.mark.parametrize("n_batches", [3])
def test_sac_runs(tmp_path: Path, n_batches: int) -> None:
    cfg = EnvConfig()
    sac = SACConfig(
        n_envs=2,
        total_steps=2 * 112 * n_batches,
        warmup_steps=2 * 112,
        batch_size=32,
        updates_per_vec_step=1,
        hidden=32,
        eval_every=1,
        eval_episodes=2,
        buffer_size=5000,
    )
    agent = SACLagrangian(cfg, sac, 0, tmp_path)
    assert agent.train() == 0
    assert agent.norm.frozen
    assert (tmp_path / "policy_best.pt").exists()
