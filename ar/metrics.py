"""AR evaluation metrics: timing distributions, anchor stability, transition smoothness.

Everything returns distributions rather than point estimates. In XR a mean frame time
hides exactly the stalls a user actually notices, so a bare mean would be misleading in
a paper table.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

# 90 Hz is the common standalone-XR refresh; frame budget is its period in ms.
DEFAULT_BUDGET_MS = 1000.0 / 90.0


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile, matching the TypeScript implementation."""
    a = np.asarray(values, dtype=np.float64)
    if a.size == 0:
        return float("nan")
    return float(np.percentile(a, p * 100.0, method="linear"))


def timing_summary(
    frame_times_ms: Sequence[float], budget_ms: float = DEFAULT_BUDGET_MS
) -> dict[str, Any]:
    """Full frame-timing distribution against a refresh-rate budget."""
    a = np.asarray(frame_times_ms, dtype=np.float64)
    if a.size == 0:
        return {"frames": 0}
    p50 = float(np.percentile(a, 50.0))
    # Relative epsilon so a frame landing exactly on budget counts as compliant, matching
    # arMetrics.ts. Guards float drift (e.g. i*(1000/90) deltas ~1 ULP over budget).
    eps = budget_ms * 1e-9
    return {
        "frames": int(a.size),
        "p50_ms": p50,
        "p95_ms": float(np.percentile(a, 95.0)),
        "p99_ms": float(np.percentile(a, 99.0)),
        "max_ms": float(a.max()),
        "mean_ms": float(a.mean()),
        "std_ms": float(a.std()),
        "fps_from_p50": float(1000.0 / p50) if p50 > 0 else float("inf"),
        # fraction of frames that met the refresh deadline
        "budget_compliance": float((a <= budget_ms + eps).mean()),
        # standard XR definition of a dropped frame: over twice the budget
        "dropped_ratio": float((a > 2.0 * budget_ms + eps).mean()),
        "budget_ms": budget_ms,
    }


def anchor_stability(positions: Sequence[Sequence[float]]) -> dict[str, Any]:
    """Jitter and drift of a nominally-static anchor, in metres.

    Measures the stability of our content *under* the platform's tracking, not the
    quality of the tracking itself. Absolute values are device-specific, so any table
    reporting these must name the device.
    """
    a = np.asarray(positions, dtype=np.float64)
    if a.size == 0:
        return {"samples": 0}
    if a.ndim != 2 or a.shape[1] != 3:
        raise ValueError(f"expected an (N, 3) array of positions, got shape {a.shape}")
    mean = a.mean(axis=0)
    dev = np.linalg.norm(a - mean, axis=1)
    return {
        "samples": int(a.shape[0]),
        "jitter_rms_m": float(np.sqrt((dev**2).mean())),
        "drift_m": float(np.linalg.norm(a[-1] - a[0])),
        "max_deviation_m": float(dev.max()),
    }


def transition_smoothness(
    depths_m: Sequence[float], laterals_deg: Sequence[float]
) -> dict[str, Any]:
    """Per-frame motion of the content, which the slew limiter is supposed to bound.

    This is a verification metric, not a tuning knob: if ``max_depth_delta_m`` exceeds
    the configured envelope limit, the controller has a bug.
    """
    d = np.abs(np.diff(np.asarray(depths_m, dtype=np.float64)))
    lat = np.abs(np.diff(np.asarray(laterals_deg, dtype=np.float64)))
    if d.size == 0:
        return {"steps": 0}
    return {
        "steps": int(d.size),
        "max_depth_delta_m": float(d.max()),
        "p95_depth_delta_m": float(np.percentile(d, 95.0)),
        "mean_depth_delta_m": float(d.mean()),
        "max_lateral_delta_deg": float(lat.max()),
        "p95_lateral_delta_deg": float(np.percentile(lat, 95.0)),
        "mean_lateral_delta_deg": float(lat.mean()),
        # fraction of frames on which the content moved at all
        "moving_frame_ratio": float((d > 1e-9).mean()),
    }


def state_distribution(states: Sequence[str]) -> dict[str, float]:
    """Fraction of frames spent in each settled state."""
    n = len(states)
    if n == 0:
        return {}
    out: dict[str, float] = {}
    for s in states:
        out[s] = out.get(s, 0.0) + 1.0 / n
    return out
