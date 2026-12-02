"""End-to-end: tune, train, evaluate and summarize on tiny budgets through the real CLI."""

import importlib.util
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def load_cli() -> Any:
    spec = importlib.util.spec_from_file_location("run_experiment", ROOT / "scripts" / "run_experiment.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_experiment"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_pipeline_one_seed(tmp_path: Path) -> None:
    cli = load_cli()
    flags = ["--smoke-test", "--results", str(tmp_path)]
    tiny = ["--set", "agent.total_steps=2000", "--set", "agent.warmup_steps=900"]
    assert cli.main(["tune", "--method", "base_stock", "--seed", "0", *flags]) == 0
    assert cli.main(["train", "--config", str(ROOT / "configs/ppo_lagrangian.yaml"), "--seed", "0", *flags, *tiny]) == 0
    for method in ("base_stock", "ppo_lagrangian"):
        assert (
            cli.main(["evaluate", "--method", method, "--seed", "0", "--stress", "nominal,tight_capacity", *flags]) == 0
        )
    assert cli.main(["summarize", *flags]) == 0
    text = (tmp_path / "summary" / "summary.md").read_text()
    assert "PPO-Lagrangian" in text and "Base-stock" in text
