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

# Minimum held-out ROC-AUC a dimension must reach before it is permitted to drive
# an interface change. A confidence gate alone is not sufficient protection: a
# dimension at chance still emits high P(high) on some clips, and because the
# rule below is an argmax across dimensions, such a dimension can win and trigger
# an adaptation on noise. Excluding it is the difference between "we are unsure"
# and "we are confidently wrong".
MIN_AUC_TO_DRIVE_ADAPTATION = 0.60

# Measured on the held-out DAiSEE Test split (results/eager/final_model_metrics.json).
# Confusion sits at chance and stayed there across 48 grid configurations as well
# as CORAL, BiLSTM, Transformer and raw-landmark variants, so it is observed but
# never acted upon.
DIMENSION_TEST_AUC = {
    "Engagement": 0.783,
    "Boredom": 0.636,
    "Frustration": 0.611,
    "Confusion": 0.489,
}

ADAPTING_DIMENSIONS = [
    d for d in DIMENSIONS
    if DIMENSION_TEST_AUC[d] >= MIN_AUC_TO_DRIVE_ADAPTATION
]
OBSERVED_ONLY_DIMENSIONS = [d for d in DIMENSIONS if d not in ADAPTING_DIMENSIONS]


def derive_states(
    probs_high: dict[str, np.ndarray],
    tau: float,
    dimensions: list[str] | None = None,
) -> list[str]:
    """probs_high: {dimension: P(high)[N]} for the same N clips, same order.
    Returns a list of N AR-vocabulary state strings.

    Only dimensions that clear MIN_AUC_TO_DRIVE_ADAPTATION participate in the
    argmax. Others may still be reported to the user (and are, in the explanation
    panel) but cannot select an adaptation. Pass `dimensions` explicitly to
    override, which the evaluation harnesses use to reproduce the ungated
    behaviour for comparison.
    """
    dims = dimensions if dimensions is not None else ADAPTING_DIMENSIONS
    missing = [d for d in dims if d not in probs_high]
    if missing:
        raise KeyError(f"no probabilities supplied for {missing}")

    N = len(next(iter(probs_high.values())))
    stacked = np.stack([np.asarray(probs_high[d]) for d in dims], axis=1)
    best_dim_idx = stacked.argmax(axis=1)
    best_conf = stacked.max(axis=1)

    states = []
    for i in range(N):
        if best_conf[i] < tau:
            states.append("unknown")
        else:
            dim = dims[best_dim_idx[i]]
            states.append(normalize_state(DIM_TO_AR_STATE[dim]))
    return states
