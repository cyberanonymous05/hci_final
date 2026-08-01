"""Train the final per-dimension models using the configuration selected for each
dimension by eager/improve_weak_dimensions.py.

Two changes from eager/train_per_dimension_models.py, each traceable to a
measured finding rather than a guess:

  1. Per-dimension configuration. The shipped models used one shared LightGBM
     config, mean-pooled features, and a fixed 0.5 threshold. The grid search
     selected aggregation, estimator, resampler and operating point separately
     per dimension on held-out Validation.

  2. ECE-based calibration. fit_temperature optimises NLL, which on these
     79-95% single-class targets pushes T to 1.20-2.45 and leaves the model
     under-confident, raising ECE (see eager/calibration_analysis.py). Selection
     is by fit_temperature_ece instead.

Everything is fitted on Train and selected on Validation. Test is touched once,
for the final reported numbers.
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import lightgbm  # noqa: F401  -- OpenMP registration guard, see conftest.py
import numpy as np
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, brier_score_loss, f1_score,
    matthews_corrcoef, precision_recall_fscore_support, roc_auc_score,
)

from eager.calibrate import (
    apply_platt, apply_temperature, ece, fit_platt_ece, fit_temperature,
    fit_temperature_ece,
)
from eager.improve_weak_dimensions import (
    AGGREGATIONS, best_threshold, candidate_models, load_windows, resamplers,
)
from eager.per_dimension_eval import DIMENSIONS

GRID_RESULTS = "results/eager/improvement_trainonly.json"
MODEL_DIR = Path("results/eager/final_models")
OUT_METRICS = "results/eager/final_model_metrics.json"
HIGH_THRESHOLD = 2


def selected_configs(path: str = GRID_RESULTS) -> dict:
    """Winning configuration per dimension, as chosen on Validation."""
    grid = json.load(open(path))["dimensions"]
    out = {}
    for dim, r in grid.items():
        b = r["best_by_validation"]
        out[dim] = {
            "aggregation": b["aggregation"],
            "model": b["model"],
            "resampler": b["resampler"],
        }
    return out


def evaluate(y: np.ndarray, p_high: np.ndarray, threshold: float) -> dict:
    pred = (p_high >= threshold).astype(int)
    probs = np.column_stack([1.0 - p_high, p_high])
    pr, rc, f1, support = precision_recall_fscore_support(
        y, pred, labels=[0, 1], zero_division=0)
    majority = np.full_like(y, int(y.mean() >= 0.5))
    return {
        "n": int(len(y)),
        "positive_rate": float(y.mean()),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "roc_auc": float(roc_auc_score(y, p_high)),
        "brier": float(brier_score_loss(y, p_high)),
        "ece": ece(probs, y),
        "majority_accuracy": float(accuracy_score(y, majority)),
        "majority_macro_f1": float(
            f1_score(y, majority, average="macro", zero_division=0)),
        "per_class": {
            name: {"precision": float(pr[i]), "recall": float(rc[i]),
                   "f1": float(f1[i]), "support": int(support[i])}
            for i, name in enumerate(["low", "high"])
        },
    }


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    data = load_windows()
    configs = selected_configs()
    models_grid, resamplers_grid = candidate_models(), resamplers()

    all_metrics = {}
    for dim in DIMENSIONS:
        cfg = configs[dim]
        t0 = time.perf_counter()

        agg = AGGREGATIONS[cfg["aggregation"]]
        X = {s: agg(data[s]["W"]) for s in ("Train", "Validation", "Test")}
        y = {s: (data[s]["labels"][dim].to_numpy() >= HIGH_THRESHOLD).astype(int)
             for s in ("Train", "Validation", "Test")}

        resample = resamplers_grid[cfg["resampler"]]
        X_fit, y_fit = ((X["Train"], y["Train"]) if resample is None
                        else resample(X["Train"], y["Train"]))
        model = models_grid[cfg["model"]]()
        model.fit(X_fit, y_fit)

        # Calibration and operating point both selected on Validation only.
        p_va_raw = model.predict_proba(X["Validation"])
        logits_va = np.log(p_va_raw + 1e-12)
        T_ece = fit_temperature_ece(logits_va, y["Validation"])
        T_nll = fit_temperature(logits_va, y["Validation"])
        A, B = fit_platt_ece(logits_va, y["Validation"])

        # Resampling shifts the base rate the model was fitted against, which
        # moves the log-odds by a constant that temperature scaling cannot undo.
        # Whichever calibrator wins on Validation is the one applied to Test.
        ece_temp = ece(apply_temperature(logits_va, T_ece), y["Validation"])
        ece_platt = ece(apply_platt(logits_va, A, B), y["Validation"])
        use_platt = ece_platt < ece_temp

        def calibrate(logits):
            return (apply_platt(logits, A, B) if use_platt
                    else apply_temperature(logits, T_ece))[:, 1]

        p_va_cal = calibrate(logits_va)
        threshold = best_threshold(y["Validation"], p_va_cal)
        p_te_cal = calibrate(np.log(model.predict_proba(X["Test"]) + 1e-12))

        metrics = {
            "config": cfg,
            "n_features": int(X["Train"].shape[1]),
            "calibrator": "platt" if use_platt else "temperature",
            "temperature_ece": float(T_ece),
            "temperature_nll_for_reference": float(T_nll),
            "platt_A": float(A),
            "platt_B": float(B),
            "validation_ece_temperature": float(ece_temp),
            "validation_ece_platt": float(ece_platt),
            "threshold": float(threshold),
            "validation": evaluate(y["Validation"], p_va_cal, threshold),
            "test": evaluate(y["Test"], p_te_cal, threshold),
            "fit_seconds": round(time.perf_counter() - t0, 1),
        }
        all_metrics[dim] = metrics

        with open(MODEL_DIR / f"{dim.lower()}.pkl", "wb") as f:
            pickle.dump({
                "model": model,
                "calibrator": "platt" if use_platt else "temperature",
                "temperature": T_ece,
                "platt": (A, B),
                "threshold": threshold,
                "aggregation": cfg["aggregation"],
            }, f)

        t = metrics["test"]
        print(f"{dim:12} {cfg['aggregation']}+{cfg['model']}+{cfg['resampler']:12} "
              f"F1={t['macro_f1']:.3f} AUC={t['roc_auc']:.3f} MCC={t['mcc']:+.3f} "
              f"ECE={t['ece']:.3f} ({metrics['fit_seconds']}s)")

    with open(OUT_METRICS, "w") as f:
        json.dump({
            "protocol": (
                "Per-dimension configuration selected on Validation by "
                "improve_weak_dimensions; temperature by ECE and threshold by "
                "macro-F1, both on Validation; Test evaluated once."
            ),
            "dimensions": all_metrics,
        }, f, indent=2)
    print(f"\nwrote {OUT_METRICS} and {MODEL_DIR}/")


if __name__ == "__main__":
    main()
