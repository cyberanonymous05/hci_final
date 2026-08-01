"""Per-class metrics and trivial-baseline comparison on the DAiSEE Test split.

Accuracy is close to meaningless on this data: three of the four dimensions are
more than 90% single-class, so a classifier that ignores its input entirely and
always predicts the majority class scores 79-96%. This script reports, for every
dimension, both the model and that trivial baseline side by side, plus
threshold-free discrimination (ROC-AUC) and chance-corrected agreement (MCC),
which are the metrics that actually distinguish signal from prior-matching.

Reads the stored calibrated Test probabilities rather than re-running inference,
so it needs no feature cache -- only results/eager/per_dimension_models/ and the
DAiSEE label CSVs.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, brier_score_loss, cohen_kappa_score,
    f1_score, matthews_corrcoef, precision_recall_fscore_support, roc_auc_score,
)

from eager.calibrate import ece

DIMENSIONS = ["Engagement", "Boredom", "Confusion", "Frustration"]
LABELS_CSV = "data/raw/daisee/Labels/TestLabels.csv"
PROBS_JSON = "results/eager/per_dimension_models/test_probs_high.json"
OUT_PATH = "results/eager/per_class_analysis.json"
HIGH_THRESHOLD = 2  # DAiSEE ordinal level >= 2 counts as "high", as in the paper


def load() -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(LABELS_CSV)
    df.columns = [c.strip() for c in df.columns]
    with open(PROBS_JSON) as f:
        probs = json.load(f)
    for d in DIMENSIONS:
        if len(probs[d]) != len(df):
            raise ValueError(
                f"{d}: {len(probs[d])} stored probabilities != {len(df)} label rows "
                "-- ordering assumption broken, results would be meaningless"
            )
    return df, probs


def analyse_dimension(y: np.ndarray, p_high: np.ndarray) -> dict:
    pred = (p_high >= 0.5).astype(int)
    probs2 = np.column_stack([1.0 - p_high, p_high])

    majority_class = int(y.mean() >= 0.5)
    majority_pred = np.full_like(y, majority_class)

    pr, rc, f1, support = precision_recall_fscore_support(
        y, pred, labels=[0, 1], zero_division=0
    )
    single_class = len(np.unique(y)) < 2

    return {
        "n": int(len(y)),
        "positive_rate": float(y.mean()),
        "model": {
            "accuracy": float(accuracy_score(y, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "mcc": None if single_class else float(matthews_corrcoef(y, pred)),
            "cohen_kappa": None if single_class else float(cohen_kappa_score(y, pred)),
            "roc_auc": None if single_class else float(roc_auc_score(y, p_high)),
            "brier": None if single_class else float(brier_score_loss(y, p_high)),
            "ece": ece(probs2, y),
        },
        "majority_baseline": {
            "predicted_class": majority_class,
            "accuracy": float(accuracy_score(y, majority_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, majority_pred)),
            "macro_f1": float(f1_score(y, majority_pred, average="macro", zero_division=0)),
        },
        "per_class": {
            name: {
                "precision": float(pr[i]),
                "recall": float(rc[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(["low", "high"])
        },
    }


def main() -> None:
    df, probs = load()
    results = {}
    for d in DIMENSIONS:
        y = (df[d].to_numpy() >= HIGH_THRESHOLD).astype(int)
        results[d] = analyse_dimension(y, np.asarray(probs[d], dtype=float))

    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(
            {
                "split": "Test",
                "high_threshold": HIGH_THRESHOLD,
                "note": (
                    "Accuracy is reported alongside a majority-class baseline because "
                    "these dimensions are severely imbalanced; ROC-AUC and MCC are the "
                    "threshold-free and chance-corrected checks."
                ),
                "dimensions": results,
            },
            f,
            indent=2,
        )

    hdr = f"{'Dimension':12} {'%high':>6} {'Acc':>6} {'Maj':>6} {'BalAcc':>7} {'MacF1':>6} {'MajF1':>6} {'AUC':>6} {'MCC':>7}"
    print(hdr)
    print("-" * len(hdr))
    for d in DIMENSIONS:
        r = results[d]
        m, b = r["model"], r["majority_baseline"]
        print(
            f"{d:12} {r['positive_rate']*100:5.1f}% {m['accuracy']:6.3f} {b['accuracy']:6.3f} "
            f"{m['balanced_accuracy']:7.3f} {m['macro_f1']:6.3f} {b['macro_f1']:6.3f} "
            f"{m['roc_auc']:6.3f} {m['mcc']:7.3f}"
        )

    print("\nMinority ('high') class detection:")
    for d in DIMENSIONS:
        h = results[d]["per_class"]["high"]
        print(
            f"  {d:12} P={h['precision']:.3f} R={h['recall']:.3f} "
            f"F1={h['f1']:.3f}  (found {int(round(h['recall']*h['support']))}/{h['support']})"
        )
    print(f"\nwrote {OUT_PATH}")


if __name__ == "__main__":
    main()
