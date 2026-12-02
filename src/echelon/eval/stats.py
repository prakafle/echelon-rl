"""Statistics for comparing policies across seeds and paired scenarios."""

from __future__ import annotations

import numpy as np
from scipy import stats


def iqm(x: np.ndarray) -> float:
    """Interquartile mean: the mean of the middle 50% of values."""
    x = np.sort(np.asarray(x, dtype=np.float64).ravel())
    n = x.size
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return float(x[lo:hi].mean()) if hi > lo else float(x.mean())


def cvar_lower(x: np.ndarray, alpha: float = 0.05) -> float:
    """Mean of the worst alpha share of outcomes (lower tail, for a quantity where higher is better)."""
    x = np.sort(np.asarray(x, dtype=np.float64).ravel())
    m = max(1, int(np.ceil(alpha * x.size)))
    return float(x[:m].mean())


def bootstrap_ci(
    x: np.ndarray, stat: str = "mean", n_boot: int = 5000, level: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=np.float64).ravel()
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    samples = x[idx]
    vals = np.array([iqm(s) for s in samples]) if stat == "iqm" else samples.mean(axis=1)
    a = (1.0 - level) / 2.0
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1.0 - a))


def t_interval(x: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Student-t confidence interval for the mean (used across seeds, where n is small)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size < 2:
        return float(x.mean()), float(x.mean())
    half = stats.t.ppf(0.5 + level / 2.0, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size)
    return float(x.mean() - half), float(x.mean() + half)


def paired_comparison(a: np.ndarray, b: np.ndarray, seed: int = 0) -> dict[str, float]:
    """Compare two methods on the same scenarios (a - b). Wilcoxon signed-rank test plus a bootstrap CI."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    d = a - b
    lo, hi = bootstrap_ci(d, seed=seed)
    p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    return {
        "mean_diff": float(d.mean()),
        "ci_low": lo,
        "ci_high": hi,
        "wilcoxon_p": p,
        "win_rate": float((d > 0).mean()),
    }
