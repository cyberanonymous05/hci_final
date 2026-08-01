"""AR affect-adaptive layer — offline evaluation harness.

This package mirrors the TypeScript controller in ``web/src/ar/`` so the paper's
quantitative results can be produced headlessly, reproducibly, and without a headset.
Both sides read the *same* ``arRules.json``; ``tests/test_ar_parity.py`` asserts the two
implementations agree on a golden sequence, so a drift between them is a test failure
rather than a silent inconsistency in the paper.
"""

from ar.rules import ComfortEnvelope, ARPresentation, load_ar_rules, request_for
from ar.controller import ARController, apply_envelope
from ar.metrics import (
    percentile,
    timing_summary,
    anchor_stability,
    transition_smoothness,
)

__all__ = [
    "ComfortEnvelope",
    "ARPresentation",
    "load_ar_rules",
    "request_for",
    "ARController",
    "apply_envelope",
    "percentile",
    "timing_summary",
    "anchor_stability",
    "transition_smoothness",
]
