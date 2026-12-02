"""Projection of a proposed action onto the set of feasible actions.

Hard operational limits are never left to the learner. Any proposed action (from an RL policy or a solver) is mapped
to the closest feasible action in a simple, cheap way:

* supplier order ``q`` in ``[0, min(Q_max, C_dc - IP_dc)]`` where ``IP_dc`` is the DC inventory position,
* store shipment ``s_k`` in ``[0, C_k - IP_k]`` where ``IP_k`` is the store inventory position,
* total shipments no larger than the DC stock on hand (scaled down proportionally when they are).

Clipping a box is the Euclidean projection onto the box. The last step is a proportional scaling rather than the exact
Euclidean projection onto the simplex-like set, because it keeps the split between stores that the policy asked for.
"""

from __future__ import annotations

import numpy as np

from echelon.env.config import EnvConfig


def project_action(
    cfg: EnvConfig,
    proposed: np.ndarray,
    dc_on_hand: np.ndarray,
    dc_position: np.ndarray,
    store_position: np.ndarray,
) -> np.ndarray:
    """Return a feasible copy of ``proposed`` (shape (N, 1 + K), physical units)."""
    proposed = np.nan_to_num(np.asarray(proposed, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    out = np.empty_like(proposed)
    q_max = np.minimum(cfg.supplier_capacity, np.maximum(0.0, cfg.dc_capacity - dc_position))
    out[:, 0] = np.clip(proposed[:, 0], 0.0, q_max)

    room = np.maximum(0.0, np.asarray(cfg.store_capacity)[None, :] - store_position)
    ship = np.clip(proposed[:, 1:], 0.0, room)
    total = ship.sum(axis=1)
    avail = np.maximum(dc_on_hand, 0.0)
    scale = np.where(total > avail, avail / np.maximum(total, 1e-12), 1.0)
    out[:, 1:] = ship * scale[:, None]
    return out


def is_feasible(
    cfg: EnvConfig,
    action: np.ndarray,
    dc_on_hand: np.ndarray,
    dc_position: np.ndarray,
    store_position: np.ndarray,
    tol: float = 1e-8,
) -> np.ndarray:
    """Boolean mask of rows of ``action`` that satisfy every hard constraint."""
    q, s = action[:, 0], action[:, 1:]
    # When a position already exceeds its capacity (possible after a stress-test change), zero is the only feasible
    # order or shipment, hence the max(0, .) on the room.
    q_room = np.minimum(cfg.supplier_capacity, np.maximum(0.0, cfg.dc_capacity - dc_position))
    s_room = np.maximum(0.0, np.asarray(cfg.store_capacity)[None, :] - store_position)
    ok = (q >= -tol) & (q <= q_room + tol)
    ok &= ((s >= -tol) & (s <= s_room + tol)).all(axis=1)
    ok &= s.sum(axis=1) <= np.maximum(dc_on_hand, 0.0) + tol
    return np.asarray(ok)
