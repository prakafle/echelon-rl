"""Load the stress-test suite."""

from __future__ import annotations

from pathlib import Path

import yaml

from echelon.env.config import StressTest


def load_stress_tests(path: str | Path) -> list[StressTest]:
    with Path(path).open() as fh:
        raw = yaml.safe_load(fh)
    return [
        StressTest(name, spec.get("description", ""), dict(spec.get("overrides", {}))) for name, spec in raw.items()
    ]
