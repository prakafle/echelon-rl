"""Summary tables, paired tests and figures, built from the files that ``evaluate`` and ``train`` write."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from echelon.env.config import EnvConfig
from echelon.eval.stats import bootstrap_ci, cvar_lower, iqm, paired_comparison, t_interval
from echelon.utils.logging import read_json, write_json

# Fixed categorical order (one color per method, never reassigned when a method is missing).
COLORS = {
    "myopic": "#257de0",
    "base_stock": "#f47230",
    "mpc_lp": "#00b894",
    "ppo_lagrangian": "#6a4ce2",
    "sac_lagrangian": "#ee7fac",
    "ppo_unconstrained": "#f2a600",
    "ppo_fixed_penalty": "#008a17",
}
LABELS = {
    "myopic": "Myopic",
    "base_stock": "Base-stock (tuned)",
    "mpc_lp": "MPC-LP (tuned)",
    "ppo_lagrangian": "PPO-Lagrangian",
    "sac_lagrangian": "SAC-Lagrangian",
    "ppo_unconstrained": "PPO, no constraints",
    "ppo_fixed_penalty": "PPO, fixed penalty",
}
PAIRS = [
    ("ppo_lagrangian", "mpc_lp"),
    ("ppo_lagrangian", "base_stock"),
    ("sac_lagrangian", "mpc_lp"),
    ("ppo_lagrangian", "sac_lagrangian"),
    ("mpc_lp", "base_stock"),
]


def load_eval(root: Path, methods: Sequence[str], tests: Sequence[str], keys: Sequence[str]) -> dict[str, Any]:
    """data[method][test][key] -> array (n_seeds, n_episodes); seeds sorted."""
    data: dict[str, Any] = {}
    for m in methods:
        seed_dirs = sorted((root / "eval" / m).glob("seed*"), key=lambda p: int(p.name[4:]))
        if not seed_dirs:
            continue
        data[m] = {"seeds": [int(p.name[4:]) for p in seed_dirs], "latency": []}
        for p in seed_dirs:
            if (p / "latency.json").exists():
                data[m]["latency"].append(read_json(p / "latency.json")["latency_ms_median"])
        for t in tests:
            files = [p / f"{t}.npz" for p in seed_dirs if (p / f"{t}.npz").exists()]
            if files:
                loaded = [np.load(f) for f in files]
                data[m][t] = {k: np.stack([x[k] for x in loaded]) for k in keys}
    return data


def method_row(d: dict[str, np.ndarray], d2: float) -> dict[str, float]:
    per_seed_profit = d["profit"].mean(axis=1)
    lo, hi = t_interval(per_seed_profit)
    pooled = d["profit"].ravel()
    iqm_lo, iqm_hi = bootstrap_ci(pooled, stat="iqm", n_boot=1000)
    c1_seed, c2_seed = d["c1_service"].mean(axis=1), d["c2_smooth"].mean(axis=1)
    return {
        "n_seeds": int(d["profit"].shape[0]),
        "profit_mean": float(per_seed_profit.mean()),
        "profit_std_seeds": float(per_seed_profit.std(ddof=1)) if per_seed_profit.size > 1 else 0.0,
        "profit_ci_low": lo,
        "profit_ci_high": hi,
        "profit_iqm": iqm(pooled),
        "profit_iqm_ci_low": iqm_lo,
        "profit_iqm_ci_high": iqm_hi,
        "profit_cvar5": cvar_lower(pooled, 0.05),
        "profit_p5": float(np.percentile(pooled, 5)),
        "fill_rate": float(d["fill_rate"].mean()),
        "fill_rate_p5": float(np.percentile(d["fill_rate"].ravel(), 5)),
        "J_c1": float(c1_seed.mean()),
        "J_c2": float(c2_seed.mean()),
        "cmdp_satisfied_seeds": float(((c1_seed <= 0) & (c2_seed <= d2)).mean()),
        "episode_feasible_rate": float(d["feasible"].mean()),
        "projected_frac": float(d["projected_frac"].mean()),
    }


def summarize(root: Path, tests: Sequence[str], methods: Sequence[str], keys: Sequence[str]) -> None:
    root = Path(root)
    d2 = EnvConfig().max_order_change
    data = load_eval(root, methods, tests, keys)
    out = root / "summary"
    out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"tables": {}, "paired": {}, "latency_ms": {}}
    for m, md in data.items():
        if md["latency"]:
            summary["latency_ms"][m] = float(np.median(md["latency"]))
    lines = [
        "# Results summary",
        "",
        "Made with `scripts/run_experiment.py summarize` from the files in `results/eval/`.",
        "",
        "Profit is per 112-day episode. Mean, std and the 95% t-interval are across seeds (each seed's mean "
        "over all test episodes). IQM and CVaR pool every seed and episode. CVaR 5% is the average profit of the "
        "worst 5% of episodes. J_c1 <= 0 means the fill rate is at least 95% on average. J_c2 <= "
        f"{d2:g} is the order-smoothness limit. 'CMDP ok' is the share of seeds meeting both on average. "
        "'Feasible eps' is the share of single episodes meeting both.",
        "",
    ]
    for t in tests:
        rows = {m: method_row(md[t], d2) for m, md in data.items() if t in md}
        if not rows:
            continue
        summary["tables"][t] = rows
        lines += [
            f"## {t}",
            "",
            "| Method | Seeds | Profit mean ± std [95% CI] | IQM [95% CI] | CVaR 5% | Fill rate | J_c1 | J_c2 "
            "| CMDP ok | Feasible eps | Latency ms |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for m, r in rows.items():
            lat = summary["latency_ms"].get(m)
            lines.append(
                f"| {LABELS.get(m, m)} | {r['n_seeds']} | {r['profit_mean']:,.0f} ± {r['profit_std_seeds']:,.0f} "
                f"[{r['profit_ci_low']:,.0f}, {r['profit_ci_high']:,.0f}] | {r['profit_iqm']:,.0f} "
                f"[{r['profit_iqm_ci_low']:,.0f}, {r['profit_iqm_ci_high']:,.0f}] | {r['profit_cvar5']:,.0f} | "
                f"{r['fill_rate']:.3f} | {r['J_c1']:+.4f} | {r['J_c2']:.3f} | {r['cmdp_satisfied_seeds']:.0%} | "
                f"{r['episode_feasible_rate']:.0%} | {'' if lat is None else f'{lat:.2f}'} |"
            )
        lines.append("")
        paired_rows = []
        for a, b in PAIRS:
            if a in data and b in data and t in data[a] and t in data[b]:
                pa, pb = data[a][t]["profit"].mean(axis=0), data[b][t]["profit"].mean(axis=0)
                res = paired_comparison(pa, pb)
                summary["paired"].setdefault(t, {})[f"{a}_vs_{b}"] = res
                paired_rows.append(
                    f"| {LABELS[a]} minus {LABELS[b]} | {res['mean_diff']:+,.0f} | [{res['ci_low']:+,.0f}, "
                    f"{res['ci_high']:+,.0f}] | {res['win_rate']:.0%} | {res['wilcoxon_p']:.2g} |"
                )
        if paired_rows:
            lines += [
                "Paired on the same test episodes (profit averaged over seeds first):",
                "",
                "| Comparison | Mean difference | 95% bootstrap CI | Episodes won | Wilcoxon p |",
                "|---|---|---|---|---|",
                *paired_rows,
                "",
            ]
    write_json(summary, out / "summary.json")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    _plot_stress(summary["tables"], tests, out / "stress_profit.png", d2)
    _plot_training(root, out / "training_curves.png")
    print(f"wrote {out / 'summary.md'}")


def _style(ax: Any) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def _plot_stress(tables: dict[str, Any], tests: Sequence[str], path: Path, d2: float) -> None:
    tests = [t for t in tests if t in tables]
    if not tests:
        return
    methods = [m for m in COLORS if any(m in tables[t] for t in tests)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    width = 0.8 / max(1, len(methods))
    x = np.arange(len(tests))
    panels = [
        ("profit_mean", "Profit per episode (mean over seeds, 95% CI)"),
        ("fill_rate", "Fill rate (dashed line = 95% target)"),
        ("J_c2", f"Order change per day / mean demand (dashed = {d2:g} limit)"),
    ]
    for ax, (key, title) in zip(axes, panels, strict=True):
        for i, m in enumerate(methods):
            vals = np.array([tables[t].get(m, {}).get(key, np.nan) for t in tests])
            xi = x - 0.4 + width * (i + 0.5)
            if key == "profit_mean":
                lo = np.array([tables[t].get(m, {}).get("profit_ci_low", np.nan) for t in tests])
                hi = np.array([tables[t].get(m, {}).get("profit_ci_high", np.nan) for t in tests])
                ax.errorbar(
                    xi, vals, yerr=[vals - lo, hi - vals], fmt="o", ms=6, color=COLORS[m], lw=2, label=LABELS[m]
                )
            else:
                ax.plot(xi, vals, "o", ms=6, color=COLORS[m], label=LABELS[m])
        if key == "fill_rate":
            ax.axhline(0.95, color="#6b6b6b", ls="--", lw=1)
        if key == "J_c2":
            ax.axhline(d2, color="#6b6b6b", ls="--", lw=1)
        ax.set_xticks(x, [t.replace("_", "\n") for t in tests], fontsize=8)
        ax.set_title(title, fontsize=10)
        _style(ax)
    axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _read_log(path: Path) -> dict[str, np.ndarray]:
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    cols: dict[str, np.ndarray] = {}
    for k in rows[0] if rows else []:
        cols[k] = np.array([float(r[k]) if r[k] not in ("", None) else np.nan for r in rows])
    return cols


def _plot_training(root: Path, path: Path) -> None:
    runs = root / "runs"
    if not runs.exists():
        return
    keys = [
        ("profit", "Training profit per episode"),
        ("J_c1", "J_c1 (fill-rate constraint, <= 0)"),
        ("J_c2", "J_c2 (smoothness, <= limit)"),
        ("lambda_1", "lambda_1"),
        ("lambda_2", "lambda_2"),
    ]
    fig, axes = plt.subplots(1, len(keys), figsize=(20, 3.8))
    for method_dir in sorted(runs.iterdir()):
        m = method_dir.name
        logs = [_read_log(p) for p in sorted(method_dir.glob("seed*/train_log.csv"))]
        logs = [lg for lg in logs if "env_steps" in lg]
        if not logs:
            continue
        n = min(len(lg["env_steps"]) for lg in logs)
        steps = logs[0]["env_steps"][:n]
        for ax, (k, title) in zip(axes, keys, strict=True):
            if k not in logs[0]:
                continue
            arr = np.stack([lg[k][:n] for lg in logs])
            mean, sd = np.nanmean(arr, axis=0), np.nanstd(arr, axis=0)
            color = COLORS.get(m, "#6b6b6b")
            ax.plot(steps, mean, color=color, lw=2, label=f"{LABELS.get(m, m)} ({len(logs)} seeds)")
            ax.fill_between(steps, mean - sd, mean + sd, color=color, alpha=0.15, lw=0)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("environment steps", fontsize=8)
            _style(ax)
    d2 = EnvConfig().max_order_change
    axes[1].axhline(0.0, color="#6b6b6b", ls="--", lw=1)
    axes[2].axhline(d2, color="#6b6b6b", ls="--", lw=1)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
