"""Real closed-loop AR demo: fixed real-data EAGER model -> gated state -> AR controller.

Every existing AR result (ar/simulate.py, results/ar/ar_summary.md) is driven by
synthetic scripted state sequences ("realistic" dwell-time simulation, "adversarial"
alternation). This closes the loop for the first time: it takes the actual trained
model from eager/run_real_honest.py (real DAiSEE face data, no label leakage, the
architectural fix in eager/encoders.py, validation-based early stopping) and runs
its real Test-set predictions -- gated by the model's own calibrated confidence, using
the same E4 gate mechanism the EAGER paper already reports -- through the identical
comfort-envelope controller (ar/controller.py) the synthetic arms use.

This does NOT show a live user interacting with AR. It shows: when the AR layer is
driven by an honest, error-prone, real-data-trained classifier instead of a scripted
sequence, does the safety envelope still hold, and how much does gating (deferring to
"unknown" under low confidence) change the adaptation behaviour versus applying every
raw prediction? That is the gap explicitly flagged in ar_summary.md's caveat.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

from model.config import load_config
from eager.edl import to_alpha
from eager.calibrate import fit_temperature, apply_temperature
from eager.gate import sweep_tau
from eager.run_real_honest import (
    CACHE, oversample_rare_classes, build_windows, train_real_only, get_test_split,
)
from ar.simulate import run_simulation
from ar.rules import normalize_state

DAISEE_STATES = ["engaged", "bored", "confused", "frustrated"]


def train_final_model(cfg):
    d = np.load(CACHE)
    Xtr, ytr, Xva, yva = d["Xtr"], d["ytr"], d["Xva"], d["yva"]
    rng = np.random.default_rng(cfg["seed"])
    Xtr_aug, ytr_aug = oversample_rare_classes(Xtr, ytr, rng, {2: 1023, 3: 1023})
    tr_w, tr_y = build_windows(Xtr_aug, ytr_aug)
    va_w, va_y = build_windows(Xva, yva)
    model = train_real_only(tr_w, tr_y, cfg, va_windows=va_w, va_y=va_y, epochs=300)
    return model, va_w, va_y


def gated_ar_sequence(pred_states, confs, tau):
    """Map predicted DAiSEE states -> AR vocabulary, deferring to 'unknown' below tau."""
    seq = []
    for state, conf in zip(pred_states, confs):
        ar_state = normalize_state(state) if conf >= tau else "unknown"
        seq.append(ar_state)
    return seq


def main():
    cfg = load_config()
    print("training final real-data model (cached ingestion, ~1-2 min)...")
    model, va_w, va_y = train_final_model(cfg)
    Xte, yte = get_test_split(cfg)
    te_w, te_y = build_windows(Xte, yte)

    # Calibrate + pick the confidence gate threshold on Validation only (never Test).
    with torch.no_grad():
        va_out = model(va_w)
        te_out = model(te_w)
    va_logits = np.log(to_alpha(va_out["fused_evidence"]).numpy())
    te_logits = np.log(to_alpha(te_out["fused_evidence"]).numpy())
    Temp = fit_temperature(va_logits, va_y.numpy())
    va_cal = apply_temperature(va_logits, Temp)
    te_cal = apply_temperature(te_logits, Temp)

    va_conf = va_cal.max(axis=1)
    va_pred = va_cal.argmax(axis=1)
    va_correct = (va_pred == va_y.numpy())
    best_tau, tau_table = sweep_tau(va_conf, va_correct, np.linspace(0.1, 0.9, 9),
                                     lam_fp=1.0, lam_defer=0.2)
    print(f"gate tau selected on Validation: {best_tau:.2f}")

    te_conf = te_cal.max(axis=1)
    te_pred = te_cal.argmax(axis=1)
    te_correct = (te_pred == te_y.numpy())
    pred_states = [DAISEE_STATES[p] for p in te_pred]
    true_states = [DAISEE_STATES[int(l)] for l in te_y.numpy()]

    # Two arms: raw (every prediction applied, however unreliable) vs gated (defer to
    # 'unknown' when calibrated confidence < tau) -- the honest comparison the gate
    # mechanism exists to make.
    raw_ar_seq = [normalize_state(s) for s in pred_states]
    gated_ar_seq = gated_ar_sequence(pred_states, te_conf, best_tau)
    oracle_ar_seq = [normalize_state(s) for s in true_states]  # upper bound: perfect affect signal

    results = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": (
            "Real closed loop: AR state sequence driven by the fixed real-DAiSEE-trained "
            "EAGER model's actual Test-split predictions (1784 clips), not a synthetic "
            "script. Clip order is ingestion order, not a real continuous session -- "
            "each clip is treated as one AR decision point. Still a system-level result, "
            "not a user study: see ar_summary.md's caveat, which applies here too."
        ),
        "affect_model": {
            "test_accuracy": float(te_correct.mean()),
            "gate_tau": best_tau,
            "gate_tau_sweep": tau_table,
            "deferred_fraction": float((te_conf < best_tau).mean()),
        },
        "arms": {},
    }
    for name, seq in [("real_raw", raw_ar_seq), ("real_gated", gated_ar_seq), ("real_oracle", oracle_ar_seq)]:
        # min_dwell_ms=0: the 600ms hysteresis dwell filter is calibrated for
        # consecutive real-time webcam frames (~11ms apart at 90fps). Here each
        # sequence entry is an independent ~10s DAiSEE clip already judged over its
        # own window, so requiring ~54 consecutive identical clip predictions before
        # a state 'settles' would filter out every short run as noise, including in
        # the oracle (true-label) sequence. Hysteresis is a within-session flicker
        # filter; it is not meaningful at across-clip granularity.
        sim = run_simulation(seq, fps=90.0, min_dwell_ms=0.0, seed=cfg["seed"], measure_overhead=True)
        results["arms"][name] = sim
        c = sim["controller"]
        print(f"[{name}] frames={c['frames']} transitions={sim['transitions']} "
              f"comfort_violation_rate={c['comfort_violation_rate']:.4f} "
              f"envelope_held={sim['envelope_respected']}")

    out_dir = Path("results/ar")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ar_real_closed_loop.json").write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out_dir / 'ar_real_closed_loop.json'}")


if __name__ == "__main__":
    main()
