"""Grid search for baseline parameters on training scenarios (never on the test scenarios).

Rule shared with the RL checkpoint selection: among settings whose average constraint values meet both thresholds,
take the highest average profit. If none meets them, take the smallest violation.
"""

from __future__ import annotations

import itertools
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from echelon.baselines.heuristics import BaseStockPolicy, Policy
from echelon.baselines.mpc import MPCPolicy
from echelon.env.config import EnvConfig
from echelon.env.scenarios import ScenarioBatch, generate_scenarios
from echelon.eval.rollout import rollout


def score(cfg: EnvConfig, profit: float, c1: float, c2: float) -> float:
    violation = max(0.0, c1) + max(0.0, c2 - cfg.max_order_change)
    return profit if violation <= 0.0 else -1e9 * (1.0 + violation)


def _evaluate(args: tuple[Callable[..., Policy], dict[str, Any], EnvConfig, ScenarioBatch]) -> dict[str, Any]:
    factory, params, cfg, scen = args
    m = rollout(factory(**params), cfg, scen)
    profit, c1, c2 = float(m.profit.mean()), float(m.c1_service.mean()), float(m.c2_smooth.mean())
    return {"params": params, "profit": profit, "c1": c1, "c2": c2, "score": score(cfg, profit, c1, c2)}


def grid_search(
    factory: Callable[..., Policy],
    grid: dict[str, list[Any]],
    cfg: EnvConfig,
    n_episodes: int,
    seed: int,
    workers: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    scen = generate_scenarios(cfg, n_episodes, seed=500_000 + seed)
    keys = list(grid)
    combos = [dict(zip(keys, vals, strict=True)) for vals in itertools.product(*(grid[k] for k in keys))]
    jobs = [(factory, p, cfg, scen) for p in combos]
    workers = workers or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_evaluate, jobs))
    else:
        results = [_evaluate(j) for j in jobs]
    best = max(results, key=lambda r: r["score"])
    return best, results


def tune_base_stock(cfg: EnvConfig, grid: dict[str, list[Any]], n_episodes: int, seed: int) -> dict[str, Any]:
    best, results = grid_search(BaseStockPolicy, grid, cfg, n_episodes, seed)
    return {"best": best, "all": results}


def tune_mpc(cfg: EnvConfig, grid: dict[str, list[Any]], n_episodes: int, seed: int) -> dict[str, Any]:
    best, results = grid_search(MPCPolicy, grid, cfg, n_episodes, seed)
    return {"best": best, "all": results}
