"""YAML experiment configs with single inheritance (``inherits: other.yaml``)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open() as fh:
        data: dict[str, Any] = yaml.safe_load(fh) or {}
    parent = data.pop("inherits", None)
    if parent is not None:
        data = deep_merge(load_config(path.parent / parent), data)
    return data


def apply_dotted(cfg: dict[str, Any], assignments: list[str]) -> dict[str, Any]:
    """Apply command-line overrides like ``agent.lr=1e-4`` (values parsed as YAML)."""
    out = copy.deepcopy(cfg)
    for item in assignments:
        key, _, raw = item.partition("=")
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return out
