"""Cross-dataset validation on the open Student-Engagement-Dataset.

Applies the DAiSEE-trained per-dimension classifiers, exactly as shipped, to an
independent, openly available image dataset. No fine-tuning, no re-calibration,
no threshold re-selection: the temperature and operating point carried in each
pickle are the ones fitted on DAiSEE.

A drop relative to DAiSEE Test is expected -- different recording conditions,
different annotators, single frames rather than clips, and a categorical rather
than ordinal taxonomy. The number is reported as measured.

Usage:
    python -m eager.run_cross_dataset_se --root /tmp/se/Student-engagement-dataset
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import lightgbm  # noqa: F401  -- OpenMP registration guard, see conftest.py
import numpy as np
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, brier_score_loss, confusion_matrix,
    f1_score, matthews_corrcoef, precision_recall_fscore_support, roc_auc_score,
)

from eager.calibrate import apply_temperature, ece
from eager.studentengagement_ingest import (
    EVALUABLE_DIMENSIONS, extract_features, labels_for,
)

MODEL_DIR = Path("results/eager/per_dimension_models")
OUT_PATH = "results/eager/cross_dataset_studentengagement.json"
CACHE = "results/eager/se_feature_cache.npz"


def evaluate(model, temperature: float, X: np.ndarray, y: np.ndarray) -> dict:
    probs_raw = model.predict_proba(X)
    probs_cal = apply_temperature(np.log(probs_raw + 1e-12), temperature)
    p_high = probs_cal[:, 1]
    pred = probs_cal.argmax(axis=1)

    pr, rc, f1, support = precision_recall_fscore_support(
        y, pred, labels=[0, 1], zero_division=0
    )
    both = len(np.unique(y)) > 1
    majority = np.full_like(y, int(y.mean() >= 0.5))

    return {
        "n": int(len(y)),
        "positive_rate": float(y.mean()),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)) if both else None,
        "roc_auc": float(roc_auc_score(y, p_high)) if both else None,
        "brier": float(brier_score_loss(y, p_high)) if both else None,
        "ece": ece(probs_cal, y),
        "majority_baseline_accuracy": float(accuracy_score(y, majority)),
        "majority_baseline_macro_f1": float(
            f1_score(y, majority, average="macro", zero_division=0)),
        "per_class": {
            name: {"precision": float(pr[i]), "recall": float(rc[i]),
                   "f1": float(f1[i]), "support": int(support[i])}
            for i, name in enumerate(["low", "high"])
        },
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=OUT_PATH)
    ap.add_argument("--cache", default=CACHE)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    cache = Path(args.cache)
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        X, classes = d["X"], list(d["classes"])
        provenance = json.loads(str(d["provenance"]))
        print(f"reusing cached features from {cache}")
    else:
        X, classes, provenance = extract_features(args.root, limit=args.limit)
        np.savez_compressed(cache, X=X, classes=np.array(classes),
                            provenance=json.dumps(provenance))
        print(f"cached features to {cache}")
    print(json.dumps(provenance, indent=2))

    results = {}
    for dim in EVALUABLE_DIMENSIONS:
        y_all = labels_for(classes, dim)
        keep = ~np.isnan(y_all)
        y = y_all[keep].astype(int)
        if len(np.unique(y)) < 2:
            results[dim] = {"skipped": "single-class after mapping"}
            continue

        with open(MODEL_DIR / f"{dim.lower()}.pkl", "rb") as f:
            bundle = pickle.load(f)
        results[dim] = evaluate(bundle["model"], bundle["temperature"], X[keep], y)
        results[dim]["excluded_unmapped_images"] = int((~keep).sum())

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({
            "protocol": (
                "DAiSEE-trained per-dimension classifiers applied unchanged to an "
                "independent open dataset. No fine-tuning, no re-calibration, no "
                "threshold re-selection."
            ),
            "caveats": [
                "single frames, not 10-second clips: temporal features undefined",
                "categorical taxonomy, not DAiSEE's ordinal intensity scale",
                "Boredom excluded: no defensible mapping onto DAiSEE's scale",
            ],
            "provenance": provenance,
            "dimensions": results,
        }, f, indent=2)

    hdr = f"{'Dimension':12} {'n':>5} {'%high':>6} {'Acc':>6} {'Maj':>6} {'BalAcc':>7} {'MacF1':>6} {'AUC':>6} {'MCC':>7}"
    print("\n" + hdr)
    print("-" * len(hdr))
    for dim, r in results.items():
        if "skipped" in r:
            print(f"{dim:12} skipped: {r['skipped']}")
            continue
        print(f"{dim:12} {r['n']:5} {r['positive_rate']*100:5.1f}% {r['accuracy']:6.3f} "
              f"{r['majority_baseline_accuracy']:6.3f} {r['balanced_accuracy']:7.3f} "
              f"{r['macro_f1']:6.3f} {r['roc_auc']:6.3f} {r['mcc']:7.3f}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
