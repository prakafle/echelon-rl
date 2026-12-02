import numpy as np
import pytest

from echelon.eval.stats import bootstrap_ci, cvar_lower, iqm, paired_comparison, t_interval


def test_iqm_ignores_tails() -> None:
    x = np.array([-1000.0, 1, 2, 3, 4, 5, 6, 1000.0])
    assert iqm(x) == pytest.approx(3.5)


def test_cvar_lower() -> None:
    assert cvar_lower(np.arange(100.0), 0.05) == pytest.approx(2.0)


def test_intervals_contain_mean() -> None:
    x = np.random.default_rng(0).normal(5, 1, 200)
    lo, hi = bootstrap_ci(x)
    assert lo < x.mean() < hi
    lo, hi = t_interval(x)
    assert lo < x.mean() < hi


def test_paired_detects_shift() -> None:
    rng = np.random.default_rng(1)
    b = rng.normal(0, 1, 300)
    res = paired_comparison(b + 0.5, b)
    assert res["mean_diff"] == pytest.approx(0.5)
    assert res["wilcoxon_p"] < 1e-6
