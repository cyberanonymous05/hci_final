"""Why temperature scaling made ECE worse on three of four dimensions.

The shipped models report ECE rising after calibration (Engagement
0.019 -> 0.053, Boredom 0.026 -> 0.102, Frustration 0.030 -> 0.053). That looks
like a bug and a reviewer will ask about it, so the mechanism is established
here rather than asserted.

The cause is an objective mismatch. eager/calibrate.fit_temperature selects T by
minimising negative log-likelihood on Validation. NLL is not ECE. On dimensions
that are 79-95% one class, NLL is dominated by the majority class and is reduced
by hedging away from confident predictions, so the fitted T lands above 1 and
flattens every probability toward 0.5. Accuracy barely moves -- it is carried by
the majority class either way -- so the model ends up systematically
*under*-confident, and ECE, which measures |confidence - accuracy|, grows.

This script recovers the pre-calibration probabilities exactly (temperature
scaling is invertible on the binary log-odds: logit_raw = T * logit_calibrated),
then sweeps T to show the ECE-optimal operating point. The sweep is computed on
Test purely as a diagnostic upper bound and is labelled as such; the actionable
recommendation is to select T by ECE on Validation, which
eager/train_per_dimension_models.py can then apply honestly.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from eager.calibrate import ece

DIMENSIONS = ["Engagement", "Boredom", "Confusion", "Frustration"]
LABELS_CSV = "data/raw/daisee/Labels/TestLabels.csv"
PROBS_JSON = "results/eager/per_dimension_models/test_probs_high.json"
METRICS_JSON = "results/eager/per_dimension_models/metrics.json"
OUT_PATH = "results/eager/calibration_analysis.json"


def logit(p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def uncalibrate(p_cal: np.ndarray, T: float) -> np.ndarray:
    """Invert temperature scaling to recover the raw model probabilities.

    Temperature scaling divides logits by T, which for the binary case is exactly
    a division of the log-odds. Multiplying back by T recovers them.
    """
    return 1.0 / (1.0 + np.exp(-T * logit(p_cal)))


def apply_T(p_raw: np.ndarray, T: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-logit(p_raw) / T))


def as_2col(p: np.ndarray) -> np.ndarray:
    return np.column_stack([1.0 - p, p])


def sweep(p_raw: np.ndarray, y: np.ndarray, grid: np.ndarray) -> list[dict]:
    rows = []
    for T in grid:
        p = apply_T(p_raw, float(T))
        P = as_2col(p)
        conf = P.max(axis=1)
        rows.append({
            "T": float(T),
            "ece": ece(P, y),
            "mean_confidence": float(conf.mean()),
            "accuracy": float((P.argmax(axis=1) == y).mean()),
        })
    return rows


def main() -> None:
    df = pd.read_csv(LABELS_CSV)
    df.columns = [c.strip() for c in df.columns]
    p_cal_all = json.load(open(PROBS_JSON))
    metrics = json.load(open(METRICS_JSON))

    grid = np.round(np.linspace(0.5, 3.0, 126), 3)
    results = {}

    for d in DIMENSIONS:
        y = (df[d].to_numpy() >= 2).astype(int)
        p_cal = np.asarray(p_cal_all[d], dtype=float)
        T_fitted = float(metrics[d]["temperature"])
        p_raw = uncalibrate(p_cal, T_fitted)

        # Recovery check: re-applying the fitted T must reproduce the stored
        # probabilities, otherwise the inversion is wrong and nothing below holds.
        recon = apply_T(p_raw, T_fitted)
        max_err = float(np.abs(recon - p_cal).max())
        if max_err > 1e-6:
            raise ValueError(f"{d}: inversion error {max_err:.2e} -- cannot trust sweep")

        rows = sweep(p_raw, y, grid)
        best = min(rows, key=lambda r: r["ece"])
        at_one = min(rows, key=lambda r: abs(r["T"] - 1.0))
        at_fitted = min(rows, key=lambda r: abs(r["T"] - T_fitted))

        results[d] = {
            "T_fitted_by_nll": T_fitted,
            "inversion_max_error": max_err,
            "no_calibration_T1": at_one,
            "as_shipped": at_fitted,
            "oracle_best_T_on_test": best,
            "ece_penalty_from_nll_fit": at_fitted["ece"] - best["ece"],
            "underconfidence_gap": at_fitted["accuracy"] - at_fitted["mean_confidence"],
        }

    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump({
            "finding": (
                "Temperature was fitted by NLL, not ECE. On these imbalanced "
                "dimensions the NLL-optimal T exceeds 1, flattening probabilities "
                "and leaving the models under-confident, which raises ECE."
            ),
            "caveat": (
                "oracle_best_T_on_test is a diagnostic upper bound selected on "
                "Test; it is not a claimable result. Select T by ECE on "
                "Validation instead."
            ),
            "dimensions": results,
        }, f, indent=2)

    hdr = (f"{'Dimension':12} {'T_nll':>6} {'ECE@T=1':>8} {'ECE@fit':>8} "
           f"{'bestT':>6} {'ECE@best':>9} {'under-conf':>11}")
    print(hdr)
    print("-" * len(hdr))
    for d, r in results.items():
        print(f"{d:12} {r['T_fitted_by_nll']:6.2f} {r['no_calibration_T1']['ece']:8.3f} "
              f"{r['as_shipped']['ece']:8.3f} {r['oracle_best_T_on_test']['T']:6.2f} "
              f"{r['oracle_best_T_on_test']['ece']:9.3f} {r['underconfidence_gap']:+11.3f}")
    print(f"\nwrote {OUT_PATH}")


if __name__ == "__main__":
    main()
