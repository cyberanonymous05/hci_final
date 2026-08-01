"""Train + calibrate four independent binary (low/high) classifiers, one per real
DAiSEE affect dimension -- the literature-comparable protocol from
eager/per_dimension_eval.py, now saved as reusable calibrated models instead of a
one-shot evaluation script.

Design rationale: the AR layer needs a single state to drive one adaptation
decision, but that must not come from training a classifier on an artificially
collapsed "dominant state" label (eager/daisee.py's argmax-across-dimensions) --
per_dimension_eval.py showed that formulation was itself suppressing performance
(macro-F1 0.26-0.34 collapsed vs 0.48-0.61 per-dimension-binary), not just the
tiny real-data volume. Instead: predict each dimension independently, calibrate
each with temperature scaling (same method used everywhere else in this project),
and let the AR-facing state be derived downstream (ar/derive_state.py) from
whichever dimension the ensemble of four calibrated models is most confident about.
"""
import json
import pickle
import time

import numpy as np
import pandas as pd

from eager.calibrate import fit_temperature, apply_temperature, ece, brier
from eager.per_dimension_eval import (
    BLENDSHAPES, DERIVED, CACHE, DIMENSIONS, N_JOBS, load_features_and_dims, make_lgbm,
)

MODEL_DIR = "results/eager/per_dimension_models"


def train_and_calibrate(dim, data):
    y_tr = data["Train"]["labels"][dim].values.astype(np.int64)
    y_va = data["Validation"]["labels"][dim].values.astype(np.int64)
    y_te = data["Test"]["labels"][dim].values.astype(np.int64)
    X_tr, X_va, X_te = data["Train"]["X"], data["Validation"]["X"], data["Test"]["X"]

    y_tr_bin = (y_tr >= 2).astype(np.int64)
    y_va_bin = (y_va >= 2).astype(np.int64)
    y_te_bin = (y_te >= 2).astype(np.int64)

    # Train on Train only here (not Train+Val): Validation must stay unseen so
    # temperature calibration on it is honest, matching eager/run_real_honest.py's
    # protocol exactly.
    model = make_lgbm()
    model.fit(X_tr, y_tr_bin)

    va_probs_raw = model.predict_proba(X_va)
    va_logits = np.log(va_probs_raw + 1e-12)
    T = fit_temperature(va_logits, y_va_bin)

    te_probs_raw = model.predict_proba(X_te)
    te_logits = np.log(te_probs_raw + 1e-12)
    te_probs_cal = apply_temperature(te_logits, T)

    preds = te_probs_cal.argmax(axis=1)
    from sklearn.metrics import accuracy_score, f1_score
    metrics = {
        "test_accuracy": float(accuracy_score(y_te_bin, preds)),
        "test_macro_f1": float(f1_score(y_te_bin, preds, average="macro", zero_division=0)),
        "test_ece_before": ece(te_probs_raw, y_te_bin),
        "test_ece_after": ece(te_probs_cal, y_te_bin),
        "test_brier": brier(te_probs_cal, y_te_bin, 2),
        "temperature": T,
    }
    return model, T, metrics, te_probs_cal, y_te_bin


def main():
    import os
    os.makedirs(MODEL_DIR, exist_ok=True)
    data = load_features_and_dims()

    all_metrics = {}
    all_test_probs = {}
    for dim in DIMENSIONS:
        print(f"\n=== {dim} ===")
        t0 = time.perf_counter()
        model, T, metrics, te_probs_cal, y_te_bin = train_and_calibrate(dim, data)
        print(f"  T={T:.2f} test_acc={metrics['test_accuracy']:.3f} "
              f"test_macro_f1={metrics['test_macro_f1']:.3f} "
              f"ece={metrics['test_ece_before']:.3f}->{metrics['test_ece_after']:.3f} "
              f"({time.perf_counter()-t0:.1f}s)")
        with open(f"{MODEL_DIR}/{dim.lower()}.pkl", "wb") as f:
            pickle.dump({"model": model, "temperature": T}, f)
        all_metrics[dim] = metrics
        all_test_probs[dim] = te_probs_cal[:, 1].tolist()  # P(high) per clip

    with open(f"{MODEL_DIR}/metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)
    with open(f"{MODEL_DIR}/test_probs_high.json", "w") as f:
        json.dump(all_test_probs, f)
    print(f"\nwrote models + metrics to {MODEL_DIR}/")


if __name__ == "__main__":
    main()
