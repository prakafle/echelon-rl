"""Command-line entry point for every experiment step.

    python scripts/run_experiment.py train    --config configs/ppo_lagrangian.yaml --seed 0
    python scripts/run_experiment.py tune     --method mpc_lp --seed 0
    python scripts/run_experiment.py evaluate --method ppo_lagrangian --seed 0
    python scripts/run_experiment.py summarize
    python scripts/run_experiment.py smoke    # everything above with tiny budgets, under two minutes

Add --smoke-test to any command to use configs/smoke.yaml budgets and write under results/smoke/.
Seeds can also come from SLURM_ARRAY_TASK_ID (use --seed -1).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np

from echelon.agents.ppo_lagrangian import PPOConfig, PPOLagrangian, load_ppo_policy
from echelon.agents.sac_lagrangian import SACConfig, SACLagrangian, load_sac_policy
from echelon.baselines import BaseStockPolicy, MPCPolicy, MyopicPolicy, Policy
from echelon.baselines.tuning import tune_base_stock, tune_mpc
from echelon.env.config import EnvConfig
from echelon.env.scenarios import generate_scenarios
from echelon.eval.report import summarize
from echelon.eval.rollout import METRIC_KEYS, measure_latency, rollout
from echelon.eval.stress import load_stress_tests
from echelon.utils.checkpoint import REQUEUE_EXIT_CODE
from echelon.utils.config import apply_dotted, deep_merge, load_config
from echelon.utils.logging import read_json, write_json
from echelon.utils.seeding import set_seed, set_threads

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
RL_CONFIGS = {
    "ppo_lagrangian": CONFIGS / "ppo_lagrangian.yaml",
    "sac_lagrangian": CONFIGS / "sac_lagrangian.yaml",
    "ppo_unconstrained": CONFIGS / "ablations" / "ppo_unconstrained.yaml",
    "ppo_fixed_penalty": CONFIGS / "ablations" / "ppo_fixed_penalty.yaml",
}
BASELINES = ("myopic", "base_stock", "mpc_lp")
ALL_METHODS = (*BASELINES, *RL_CONFIGS)


# ---------------------------------------------------------------------- helpers
def results_root(smoke: bool, override: str | None) -> Path:
    if override:
        return Path(override)
    return ROOT / "results" / ("smoke" if smoke else "")


def resolve_seed(seed: int) -> int:
    if seed >= 0:
        return seed
    task = os.environ.get("SLURM_ARRAY_TASK_ID")
    if task is None:
        raise SystemExit("--seed -1 needs SLURM_ARRAY_TASK_ID")
    return int(task)


def load(path: Path, smoke: bool, sets: list[str]) -> dict[str, Any]:
    cfg = load_config(path)
    if smoke:
        cfg = deep_merge(cfg, load_config(CONFIGS / "smoke.yaml"))
    return apply_dotted(cfg, sets)


def agent_config(algo: str, raw: dict[str, Any]) -> PPOConfig | SACConfig:
    cls: type[PPOConfig] | type[SACConfig] = PPOConfig if algo == "ppo" else SACConfig
    names = {f.name for f in fields(cls)}
    return cls.from_dict({k: v for k, v in raw.items() if k in names})


# ---------------------------------------------------------------------- commands
def cmd_train(args: argparse.Namespace) -> int:
    cfg = load(Path(args.config), args.smoke_test, args.set)
    seed = resolve_seed(args.seed)
    set_seed(seed)
    set_threads()
    env_cfg = EnvConfig.from_dict(cfg.get("env"))
    method = cfg["method"]
    out = results_root(args.smoke_test, args.results) / "runs" / method / f"seed{seed}"
    if (out / "DONE").exists() and not args.force:
        print(f"{out} already finished, skipping (use --force to retrain)")
        return 0
    agent_cfg = agent_config(cfg["algo"], cfg["agent"])
    print(f"training {method} seed {seed} -> {out}", flush=True)
    t0 = time.time()
    if isinstance(agent_cfg, PPOConfig):
        code = PPOLagrangian(env_cfg, agent_cfg, seed, out).train(resume=not args.force)
    else:
        code = SACLagrangian(env_cfg, agent_cfg, seed, out).train(resume=not args.force)
    print(f"exit code {code} after {time.time() - t0:.1f} s", flush=True)
    return code


def cmd_tune(args: argparse.Namespace) -> int:
    cfg = load(CONFIGS / "baselines.yaml", args.smoke_test, args.set)
    seed = resolve_seed(args.seed)
    set_seed(seed)
    env_cfg = EnvConfig.from_dict(cfg.get("env"))
    out = results_root(args.smoke_test, args.results) / "baselines" / args.method / f"seed{seed}"
    t0 = time.time()
    if args.method == "myopic":
        result: dict[str, Any] = {"best": {"params": {}}}
    else:
        spec = cfg["tuning"][args.method]
        tuner = tune_base_stock if args.method == "base_stock" else tune_mpc
        result = tuner(env_cfg, spec["grid"], spec["episodes"], seed)
    result["seconds"] = time.time() - t0
    write_json(result, out / "params.json")
    print(f"{args.method} seed {seed}: {result['best']} ({result['seconds']:.1f} s)")
    return 0


def build_policy(method: str, seed: int, root: Path, env_cfg: EnvConfig) -> Policy:
    if method in BASELINES:
        params = read_json(root / "baselines" / method / f"seed{seed}" / "params.json")["best"]["params"]
        if method == "myopic":
            return MyopicPolicy()
        if method == "base_stock":
            return BaseStockPolicy(**params)
        return MPCPolicy(**params)
    run = root / "runs" / method / f"seed{seed}"
    resolved = read_json(run / "config_resolved.json")
    ckpt = run / "policy_best.pt"
    if resolved["algo"] == "ppo_lagrangian":
        pol = load_ppo_policy(ckpt, env_cfg, resolved["ppo"]["hidden"])
    else:
        pol = load_sac_policy(ckpt, env_cfg, resolved["sac"]["hidden"])
    pol.name = method
    return pol


def cmd_evaluate(args: argparse.Namespace) -> int:
    cfg = load(CONFIGS / "env.yaml", args.smoke_test, args.set)
    seed = resolve_seed(args.seed)
    set_seed(seed)
    set_threads()
    root = results_root(args.smoke_test, args.results)
    base_cfg = EnvConfig.from_dict(cfg.get("env"))
    ev = cfg["evaluation"]
    tests = load_stress_tests(CONFIGS / "stress_tests.yaml")
    if args.stress != "all":
        tests = [t for t in tests if t.name in args.stress.split(",")]
    out = root / "eval" / args.method / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    for i, test in enumerate(tests):
        env_cfg = test.apply(base_cfg)
        policy = build_policy(args.method, seed, root, env_cfg)
        # Same scenarios for every method and seed: the seed depends only on the stress test.
        scen = generate_scenarios(env_cfg, ev["test_episodes"], seed=ev["test_seed"] + 1000 * i)
        t0 = time.time()
        m = rollout(policy, env_cfg, scen, batch_size=64 if args.method == "mpc_lp" else 256)
        np.savez_compressed(out / f"{test.name}.npz", **m.as_dict())  # type: ignore[arg-type]
        print(
            f"{args.method} seed {seed} {test.name}: profit {m.profit.mean():.0f} fill {m.fill_rate.mean():.3f} "
            f"c1 {m.c1_service.mean():+.4f} c2 {m.c2_smooth.mean():.3f} feasible {m.feasible.mean():.2f} "
            f"({time.time() - t0:.1f} s)",
            flush=True,
        )
    lat = measure_latency(build_policy(args.method, seed, root, base_cfg), base_cfg, ev["latency_decisions"], seed)
    write_json(lat, out / "latency.json")
    print(f"latency {lat}")
    return 0


def cmd_summarize(args: argparse.Namespace) -> int:
    root = results_root(args.smoke_test, args.results)
    tests = [t.name for t in load_stress_tests(CONFIGS / "stress_tests.yaml")]
    summarize(root, tests, ALL_METHODS, METRIC_KEYS)
    return 0


def cmd_smoke(args: argparse.Namespace) -> int:
    """Run the whole pipeline on tiny budgets for seeds 0 and 1."""
    t0 = time.time()
    flags = ["--smoke-test"] + (["--results", args.results] if args.results else [])
    for seed in (0, 1):
        for method in BASELINES:
            main(["tune", "--method", method, "--seed", str(seed), *flags])
        for path in RL_CONFIGS.values():
            main(["train", "--config", str(path), "--seed", str(seed), "--force", *flags])
        for method in ALL_METHODS:
            main(["evaluate", "--method", method, "--seed", str(seed), *flags])
    main(["summarize", *flags])
    print(f"smoke test finished in {time.time() - t0:.1f} s")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--smoke-test", action="store_true", help="tiny budgets, results under results/smoke/")
        sp.add_argument("--results", default=None, help="results root (default results/ or results/smoke/)")
        sp.add_argument("--set", action="append", default=[], help="config override, e.g. agent.lr=1e-4")

    t = sub.add_parser("train")
    t.add_argument("--config", required=True)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--force", action="store_true", help="ignore existing checkpoints and retrain")
    common(t)
    tu = sub.add_parser("tune")
    tu.add_argument("--method", choices=BASELINES, required=True)
    tu.add_argument("--seed", type=int, default=0)
    common(tu)
    e = sub.add_parser("evaluate")
    e.add_argument("--method", choices=ALL_METHODS, required=True)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--stress", default="all", help="comma-separated stress-test names or 'all'")
    common(e)
    s = sub.add_parser("summarize")
    common(s)
    sm = sub.add_parser("smoke")
    sm.add_argument("--results", default=None)

    args = p.parse_args(argv)
    handler = {
        "train": cmd_train,
        "tune": cmd_tune,
        "evaluate": cmd_evaluate,
        "summarize": cmd_summarize,
        "smoke": cmd_smoke,
    }[args.cmd]
    return handler(args)


if __name__ == "__main__":
    code = main()
    sys.exit(code if code in (0, REQUEUE_EXIT_CODE) else 1)
