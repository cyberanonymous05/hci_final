"""Derive the single AR-facing state from four independent, calibrated per-dimension
predictions (eager/train_per_dimension_models.py), instead of training one model on
an artificially collapsed "dominant state" label.

Rule: take the dimension with the highest calibrated P(high) across
Engagement/Boredom/Confusion/Frustration for that clip. If the maximum P(high) is
below a confidence gate (selected on Validation, same E4 gate mechanism used
elsewhere in this project -- eager/gate.py), defer to "unknown" rather than commit
to a low-confidence state. Engagement's "high" maps to the AR vocabulary's "focus"
state (ar/rules.py's existing alias); the other three map directly.
"""
from __future__ import annotations

import numpy as np

from ar.rules import normalize_state

DIM_TO_AR_STATE = {
    "Engagement": "engaged",   # normalize_state maps engaged -> focus
    "Boredom": "bored",
    "Confusion": "confused",
    "Frustration": "frustrated",
}
DIMENSIONS = list(DIM_TO_AR_STATE.keys())


def derive_states(probs_high: dict[str, np.ndarray], tau: float) -> list[str]:
    """probs_high: {dimension: P(high)[N]} for the same N clips, same order.
    Returns a list of N AR-vocabulary state strings."""
    N = len(next(iter(probs_high.values())))
    stacked = np.stack([np.asarray(probs_high[d]) for d in DIMENSIONS], axis=1)  # [N, 4]
    best_dim_idx = stacked.argmax(axis=1)
    best_conf = stacked.max(axis=1)

    states = []
    for i in range(N):
        if best_conf[i] < tau:
            states.append("unknown")
        else:
            dim = DIMENSIONS[best_dim_idx[i]]
            states.append(normalize_state(DIM_TO_AR_STATE[dim]))
    return states
