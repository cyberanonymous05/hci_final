"""Offline AR adaptation simulation — produces the paper's AR results tables.

Runs a replayed affect-state sequence through the exact controller the live AR layer
uses, and reports what happened. No headset, no participants, fully deterministic.

What this evaluates, precisely:
  - that the comfort envelope holds under adversarial input (a correctness claim)
  - how much work the envelope is doing (the clamp/violation rates)
  - what the controller costs per frame (a performance claim)

What this does NOT evaluate: whether any of it helps a user. That needs a study.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ar.controller import ARController
from ar.metrics import (
    anchor_stability,
    state_distribution,
    timing_summary,
    transition_smoothness,
)
from ar.rules import load_ar_rules

# Fallback only. The authoritative list is cfg["ar"]["states"] in config/default.yaml;
# see `ar_config()`.
STATES = ["focus", "boredom", "frustration", "confusion", "unknown"]


def ar_config(path: str = "config/default.yaml") -> dict[str, Any]:
    """Read the `ar:` block via the project's existing config loader.

    Falls back to built-in defaults when the config is absent, so the simulation stays
    runnable from a bare checkout and in tests.
    """
    try:
        from model.config import load_config

        return load_config(path).get("ar", {}) or {}
    except (ImportError, FileNotFoundError):
        return {}


class Hysteresis:
    """Minimum-dwell filter — mirrors the 2D dashboard's, and arSession.ts's.

    In AR the consequence of flicker is not a restyled panel but content physically
    lurching in the field of view, so this is load-bearing rather than cosmetic.
    """

    def __init__(self, min_dwell_ms: float) -> None:
        self.min_dwell_ms = min_dwell_ms
        self._held: str | None = None
        self._candidate: str | None = None
        self._since = 0.0

    def update(self, state: str, now_ms: float) -> str:
        if self._held is None:
            self._held = self._candidate = state
            self._since = now_ms
            return self._held
        if state != self._candidate:
            self._candidate = state
            self._since = now_ms
        if state != self._held and now_ms - self._since >= self.min_dwell_ms:
            self._held = state
        return self._held


def generate_state_sequence(
    n_frames: int,
    seed: int,
    mean_dwell_frames: int = 90,
    states: Sequence[str] | None = None,
) -> list[str]:
    """A replayable affect-state sequence with realistic dwell behaviour.

    Deliberately *not* i.i.d. per frame: real affect state persists for seconds at a
    time, and an i.i.d. sequence would make the hysteresis filter look far more
    effective than it is. Dwell lengths are geometric, which is the memoryless
    assumption — conservative, and documented as such.
    """
    rng = np.random.default_rng(seed)
    seq: list[str] = []
    while len(seq) < n_frames:
        state = STATES[int(rng.integers(0, len(STATES)))]
        dwell = int(rng.geometric(1.0 / mean_dwell_frames))
        seq.extend([state] * dwell)
    return seq[:n_frames]


def adversarial_state_sequence(n_frames: int) -> list[str]:
    """Worst case for the controller: alternate the two most distant states every frame.

    Included because a controller that only holds up on well-behaved input has not
    been tested. If the envelope survives this, the bound is structural.
    """
    return [("frustration" if i % 2 == 0 else "focus") for i in range(n_frames)]


def run_simulation(
    states: Sequence[str],
    fps: float = 90.0,
    min_dwell_ms: float = 600.0,
    seed: int = 42,
    measure_overhead: bool = True,
) -> dict[str, Any]:
    """Replay a state sequence through the controller and collect every metric."""
    env, _ = load_ar_rules()
    frame_ms = 1000.0 / fps
    hyst = Hysteresis(min_dwell_ms)
    ctrl = ARController("unknown", env)

    depths: list[float] = []
    laterals: list[float] = []
    settled: list[str] = []
    controller_ns: list[int] = []

    for i, raw_state in enumerate(states):
        now = i * frame_ms
        s = hyst.update(raw_state, now)
        t0 = time.perf_counter_ns()
        result = ctrl.step(s)
        controller_ns.append(time.perf_counter_ns() - t0)
        settled.append(s)
        depths.append(result.presentation.depth_m)
        laterals.append(result.presentation.lateral_offset_deg)

    smooth = transition_smoothness(depths, laterals)

    # Verification, not decoration: the slew limiter's whole job is to make these
    # bounds hold. If they don't, the numbers below are meaningless.
    assert smooth["max_depth_delta_m"] <= env.max_depth_delta_m_per_frame + 1e-9, (
        f"slew limiter violated: {smooth['max_depth_delta_m']} > "
        f"{env.max_depth_delta_m_per_frame}"
    )
    assert smooth["max_lateral_delta_deg"] <= env.max_lateral_delta_deg_per_frame + 1e-9

    assert min(depths) >= env.depth_min_m - 1e-9, "depth left the comfort envelope"
    assert max(depths) <= env.depth_max_m + 1e-9, "depth left the comfort envelope"

    controller_ms = [ns / 1e6 for ns in controller_ns]

    out: dict[str, Any] = {
        "config": {
            "frames": len(states),
            "fps": fps,
            "min_dwell_ms": min_dwell_ms,
            "seed": seed,
            "envelope": {
                "depth_m": [env.depth_min_m, env.depth_max_m],
                "max_depth_delta_m_per_frame": env.max_depth_delta_m_per_frame,
                "max_lateral_delta_deg_per_frame": env.max_lateral_delta_deg_per_frame,
            },
        },
        "controller": ctrl.report(),
        "smoothness": smooth,
        "state_distribution": state_distribution(settled),
        "transitions": int(sum(1 for a, b in zip(settled, settled[1:]) if a != b)),
        "depth_range_m": [float(min(depths)), float(max(depths))],
        "envelope_respected": True,
    }

    if measure_overhead:
        out["controller_cost"] = {
            **timing_summary(controller_ms, budget_ms=frame_ms),
            "note": (
                "Per-frame cost of the adaptation controller only, measured on the "
                "machine named in the results header. Excludes rendering. The frame "
                "budget shown is the 90 Hz period for reference; this is a component "
                "cost, not an end-to-end frame time."
            ),
        }
        budget = 1000.0 / fps
        out["controller_cost"]["budget_fraction_p99"] = float(
            np.percentile(controller_ms, 99.0) / budget
        )

    return out


def run_all(
    n_frames: int = 10_000, seed: int = 42, out_dir: Path | None = None
) -> dict[str, Any]:
    """Run every simulation arm and write the results bundle."""
    results: dict[str, Any] = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arms": {},
    }

    results["arms"]["realistic"] = run_simulation(
        generate_state_sequence(n_frames, seed), seed=seed
    )
    results["arms"]["adversarial"] = run_simulation(
        adversarial_state_sequence(n_frames), seed=seed
    )
    # No hysteresis: isolates how much of the stability comes from the dwell filter
    # versus from the slew limiter.
    results["arms"]["no_hysteresis"] = run_simulation(
        generate_state_sequence(n_frames, seed), min_dwell_ms=0.0, seed=seed
    )

    # Static-anchor stability under synthetic tracking noise. Standing in for real
    # device traces until a headset capture is available — labelled as such.
    rng = np.random.default_rng(seed)
    noise_mm = 1.5
    positions = rng.normal(0.0, noise_mm / 1000.0, size=(n_frames, 3))
    results["anchor_stability_synthetic"] = {
        **anchor_stability(positions),
        "note": (
            f"Synthetic tracking noise, sigma={noise_mm} mm per axis. Placeholder for a "
            "real device capture; NOT a measurement of any physical headset."
        ),
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "ar_simulation.json").write_text(json.dumps(results, indent=2))
        (out_dir / "ar_summary.md").write_text(format_markdown(results))

    return results


def format_markdown(results: dict[str, Any]) -> str:
    """Human-readable summary with the caveats attached, not stripped."""
    lines = [
        "# AR Adaptive Layer — Simulation Results",
        "",
        f"Generated: {results['generated_utc']}",
        "",
        "> **Scope.** These are *system* results: they characterise the adaptation",
        "> controller's correctness and cost. They say nothing about whether AR",
        "> adaptation benefits users — that requires a study with participants, which",
        "> this work does not have.",
        "",
        "## Controller behaviour by arm",
        "",
        "| Arm | Frames | Transitions | Comfort violation rate | Max depth step (m) | Max lateral step (deg) | Envelope held |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, arm in results["arms"].items():
        c = arm["controller"]
        s = arm["smoothness"]
        lines.append(
            f"| {name} | {c['frames']} | {arm['transitions']} | "
            f"{c['comfort_violation_rate']:.4f} | {s['max_depth_delta_m']:.6f} | "
            f"{s['max_lateral_delta_deg']:.6f} | "
            f"{'yes' if arm['envelope_respected'] else 'NO'} |"
        )

    lines += [
        "",
        "## Controller cost per frame",
        "",
        "Adaptation-controller time only; excludes rendering. State the machine and",
        "Python version alongside this table in the paper.",
        "",
        "| Arm | p50 (ms) | p95 (ms) | p99 (ms) | p99 as fraction of 90 Hz budget |",
        "|---|---|---|---|---|",
    ]
    for name, arm in results["arms"].items():
        cc = arm.get("controller_cost")
        if cc and cc.get("frames"):
            lines.append(
                f"| {name} | {cc['p50_ms']:.5f} | {cc['p95_ms']:.5f} | "
                f"{cc['p99_ms']:.5f} | {cc['budget_fraction_p99']:.5f} |"
            )

    st = results["anchor_stability_synthetic"]
    lines += [
        "",
        "## Anchor stability (synthetic)",
        "",
        f"- Samples: {st['samples']}",
        f"- Jitter RMS: {st['jitter_rms_m'] * 1000:.3f} mm",
        f"- Drift: {st['drift_m'] * 1000:.3f} mm",
        f"- Max deviation: {st['max_deviation_m'] * 1000:.3f} mm",
        "",
        f"**{st['note']}**",
        "",
        "## How to read these numbers",
        "",
        "- **Comfort violation rate** is how often the raw rule output had to be",
        "  constrained. It is a property of the rule table, not a defect: a rate near",
        "  zero would mean the envelope is never binding and the rules are timid.",
        "- **Max depth/lateral step** should equal the configured slew limit exactly on",
        "  the adversarial arm. That is the bound being demonstrated, not achieved.",
        "- **Controller cost** is expected to be a small fraction of the frame budget.",
        "  This is a cheap-arithmetic result, and should be presented as such rather",
        "  than as evidence about affect-recognition quality.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the AR adaptation simulation.")
    ap.add_argument("--frames", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="results/ar")
    args = ap.parse_args()

    results = run_all(n_frames=args.frames, seed=args.seed, out_dir=Path(args.out))
    print(format_markdown(results))


if __name__ == "__main__":
    main()
