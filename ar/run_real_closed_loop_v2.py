"""Real closed-loop AR demo, v2: driven by four independent per-dimension models
(eager/train_per_dimension_models.py) instead of one model trained on the
collapsed "dominant state" label (ar/run_real_closed_loop.py, v1).

Same protocol as v1 otherwise: gate threshold selected on Validation only, AR state
sequence run through the identical comfort-envelope controller, no cross-clip
hysteresis (each entry is an independent ~10s clip, not a real-time video frame --
see the note in run_real_closed_loop.py's v1 for why hysteresis does not apply here).
"""
import json
import time
from pathlib import Path

import numpy as np

from eager.gate import sweep_tau
from eager.per_dimension_eval import load_features_and_dims
from eager.train_per_dimension_models import train_and_calibrate
from ar.derive_state import derive_states, DIMENSIONS as DIMS, DIM_TO_AR_STATE
from ar.rules import normalize_state
from ar.simulate import run_simulation
from model.config import load_config


def get_probs_and_labels(dim, model, T, data, split):
    from eager.calibrate import apply_temperature
    X = data[split]["X"]
    y = data[split]["labels"][dim].values.astype(np.int64)
    y_bin = (y >= 2).astype(np.int64)
    probs_raw = model.predict_proba(X)
    logits = np.log(probs_raw + 1e-12)
    probs_cal = apply_temperature(logits, T)
    return probs_cal[:, 1], y_bin  # P(high), true binary label


def oracle_states(data, split):
    """Priority order (most disruptive first): Frustration > Confusion > Boredom >
    Engagement. First dimension whose TRUE level is 'high' (>=2) wins; default to
    'engaged' if none are elevated."""
    priority = ["Frustration", "Confusion", "Boredom", "Engagement"]
    labels = data[split]["labels"]
    N = len(labels)
    levels = {d: labels[d].values for d in priority}
    states = []
    for i in range(N):
        chosen = None
        for d in priority:
            if levels[d][i] >= 2:
                chosen = d
                break
        if chosen is None:
            chosen = "Engagement"
        states.append(normalize_state(DIM_TO_AR_STATE[chosen]))
    return states


def main():
    cfg = load_config()
    print("training + calibrating 4 per-dimension models...")
    data = load_features_and_dims()

    models = {}
    dim_metrics = {}
    for dim in DIMS:
        model, T, metrics, _, _ = train_and_calibrate(dim, data)
        models[dim] = (model, T)
        dim_metrics[dim] = metrics
        print(f"  {dim}: test_macro_f1={metrics['test_macro_f1']:.3f} T={T:.2f}")

    va_probs, va_correct_per_dim = {}, {}
    te_probs = {}
    for dim in DIMS:
        model, T = models[dim]
        p_va, y_va = get_probs_and_labels(dim, model, T, data, "Validation")
        p_te, y_te = get_probs_and_labels(dim, model, T, data, "Test")
        va_probs[dim] = p_va
        va_correct_per_dim[dim] = (p_va >= 0.5).astype(int) == y_va
        te_probs[dim] = p_te

    # Gate: was the max-confidence dimension's high/low call correct, on Validation.
    va_stacked = np.stack([va_probs[d] for d in DIMS], axis=1)
    va_best_dim = va_stacked.argmax(axis=1)
    va_best_conf = va_stacked.max(axis=1)
    va_correct_stacked = np.stack([va_correct_per_dim[d] for d in DIMS], axis=1)
    va_top1_correct = va_correct_stacked[np.arange(len(va_best_dim)), va_best_dim]

    best_tau, tau_table = sweep_tau(va_best_conf, va_top1_correct, np.linspace(0.1, 0.9, 9),
                                     lam_fp=1.0, lam_defer=0.2)
    print(f"\ngate tau selected on Validation: {best_tau:.2f}")

    raw_seq = derive_states(te_probs, tau=0.0)       # every prediction applied
    gated_seq = derive_states(te_probs, tau=best_tau)  # deferred below tau
    oracle_seq = oracle_states(data, "Test")

    stacked_te = np.stack([te_probs[d] for d in DIMS], axis=1)
    deferred_fraction = float((stacked_te.max(axis=1) < best_tau).mean())

    results = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": (
            "v2: AR state derived from FOUR independent per-dimension calibrated "
            "models (literature-comparable protocol), not the collapsed "
            "dominant-state model used in run_real_closed_loop.py (v1). Same "
            "controller, same no-cross-clip-hysteresis rationale as v1."
        ),
        "per_dimension_test_macro_f1": {d: dim_metrics[d]["test_macro_f1"] for d in DIMS},
        "gate_tau": best_tau, "gate_tau_sweep": tau_table,
        "deferred_fraction": deferred_fraction,
        "arms": {},
    }

    for name, seq in [("v2_raw", raw_seq), ("v2_gated", gated_seq), ("v2_oracle", oracle_seq)]:
        sim = run_simulation(seq, fps=90.0, min_dwell_ms=0.0, seed=cfg["seed"], measure_overhead=True)
        results["arms"][name] = sim
        c = sim["controller"]
        print(f"[{name}] frames={c['frames']} transitions={sim['transitions']} "
              f"comfort_violation_rate={c['comfort_violation_rate']:.4f} "
              f"envelope_held={sim['envelope_respected']} state_dist={sim['state_distribution']}")

    out_dir = Path("results/ar")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ar_real_closed_loop_v2.json").write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out_dir / 'ar_real_closed_loop_v2.json'}")


if __name__ == "__main__":
    main()
