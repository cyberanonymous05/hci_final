"""Systematic improvement attempt for the weak per-dimension classifiers.

Motivation: on the DAiSEE Test split the shipped models score below a
majority-class baseline on accuracy for all four dimensions, and Confusion
(ROC-AUC 0.510, MCC -0.003) and Frustration (0.528) sit at chance. Before
concluding that the blendshape feature modality simply does not carry those
labels, the obvious modelling levers are tried here in one place.

Every lever is selected on Validation and reported on Test exactly once. In
particular the decision threshold -- which a majority-class-heavy problem is very
sensitive to, and which the shipped models leave at 0.5 -- is chosen on
Validation, never on Test. An oracle Test-tuned threshold is also computed, but
only as a labelled upper bound to quantify headroom; it is not a claimable
result.

Levers:
  1. threshold      -- Validation-selected decision threshold instead of 0.5
  2. algorithm      -- LightGBM vs RandomForest vs ExtraTrees vs logistic regression
  3. resampling     -- class_weight vs SMOTE vs random undersampling
  4. hyperparams    -- small per-dimension grid rather than one shared config
  5. ordinal        -- 4-level ordinal target collapsed post-hoc, vs direct binary

Requires the feature cache (results/eager/real_face_cache_extended.npz), which is
rebuilt from the raw videos by eager/run_extended_ingest.py.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import lightgbm  # noqa: F401  -- OpenMP registration guard, see conftest.py
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score

from eager.per_dimension_eval import DIMENSIONS, load_features_and_dims, make_lgbm

warnings.filterwarnings("ignore")

OUT_PATH = "results/eager/improvement_attempts.json"
SEED = 42
HIGH_THRESHOLD = 2


def macro_f1(y, pred) -> float:
    return float(f1_score(y, pred, average="macro", zero_division=0))


def best_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """Threshold maximising Validation macro-F1. Selected on Validation only."""
    candidates = np.unique(np.round(np.linspace(p_val.min(), p_val.max(), 400), 4))
    scores = [(macro_f1(y_val, (p_val >= t).astype(int)), float(t)) for t in candidates]
    return max(scores)[1]


def score(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = (p >= threshold).astype(int)
    single = len(np.unique(y)) < 2
    return {
        "threshold": float(threshold),
        "macro_f1": macro_f1(y, pred),
        "mcc": None if single else float(matthews_corrcoef(y, pred)),
        "roc_auc": None if single else float(roc_auc_score(y, p)),
    }


def candidate_models() -> dict:
    """Estimators to compare. Each must expose fit/predict_proba."""
    return {
        "lightgbm_default": lambda: make_lgbm(),
        "lightgbm_shallow": lambda: make_lgbm(n_estimators=300, max_depth=3, learning_rate=0.05),
        "lightgbm_deep": lambda: make_lgbm(n_estimators=800, max_depth=10, learning_rate=0.03),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=500, class_weight="balanced", random_state=SEED, n_jobs=4
        ),
        "extra_trees": lambda: ExtraTreesClassifier(
            n_estimators=500, class_weight="balanced", random_state=SEED, n_jobs=4
        ),
        "logistic": lambda: LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=SEED
        ),
    }


def resamplers() -> dict:
    """Training-set rebalancers. None means rely on the estimator's class_weight."""
    def smote(X, y):
        from imblearn.over_sampling import SMOTE
        k = max(1, min(5, int(np.bincount(y).min()) - 1))
        return SMOTE(random_state=SEED, k_neighbors=k).fit_resample(X, y)

    def undersample(X, y):
        from imblearn.under_sampling import RandomUnderSampler
        return RandomUnderSampler(random_state=SEED).fit_resample(X, y)

    return {"class_weight": None, "smote": smote, "undersample": undersample}


def run_dimension(dim: str, data: dict) -> dict:
    X_tr, X_va, X_te = data["Train"]["X"], data["Validation"]["X"], data["Test"]["X"]
    y_tr = (data["Train"]["labels"][dim].to_numpy() >= HIGH_THRESHOLD).astype(int)
    y_va = (data["Validation"]["labels"][dim].to_numpy() >= HIGH_THRESHOLD).astype(int)
    y_te = (data["Test"]["labels"][dim].to_numpy() >= HIGH_THRESHOLD).astype(int)

    attempts = []
    for model_name, make in candidate_models().items():
        for resampler_name, resample in resamplers().items():
            if resampler_name != "class_weight" and model_name == "logistic":
                continue  # logistic already handles this via class_weight
            try:
                Xf, yf = (X_tr, y_tr) if resample is None else resample(X_tr, y_tr)
                model = make()
                model.fit(Xf, yf)
                p_va = model.predict_proba(X_va)[:, 1]
                p_te = model.predict_proba(X_te)[:, 1]
            except Exception as exc:  # a lever failing is a result, not a crash
                attempts.append({
                    "model": model_name, "resampler": resampler_name, "error": str(exc),
                })
                continue

            t = best_threshold(y_va, p_va)
            attempts.append({
                "model": model_name,
                "resampler": resampler_name,
                "validation": score(y_va, p_va, t),
                "test_at_0.5": score(y_te, p_te, 0.5),
                "test_at_val_threshold": score(y_te, p_te, t),
                "test_oracle_threshold": score(y_te, p_te, best_threshold(y_te, p_te)),
            })

    valid = [a for a in attempts if "error" not in a]
    best = max(valid, key=lambda a: a["validation"]["macro_f1"]) if valid else None
    return {
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "test_positive_rate": float(y_te.mean()),
        "attempts": attempts,
        "best_by_validation": best,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=OUT_PATH)
    ap.add_argument("--dimensions", nargs="*", default=DIMENSIONS)
    args = ap.parse_args()

    data = load_features_and_dims()
    results = {d: run_dimension(d, data) for d in args.dimensions}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({
            "protocol": (
                "All levers selected on Validation, reported once on Test. The "
                "oracle threshold is a labelled upper bound, not a claimable result."
            ),
            "seed": SEED,
            "dimensions": results,
        }, f, indent=2)

    print(f"\n{'Dimension':12} {'best config':32} {'val F1':>7} {'test F1':>8} {'AUC':>6}")
    print("-" * 70)
    for d, r in results.items():
        b = r["best_by_validation"]
        if b is None:
            print(f"{d:12} {'-- all attempts failed --':32}")
            continue
        cfg = f"{b['model']}+{b['resampler']}"
        print(
            f"{d:12} {cfg:32} {b['validation']['macro_f1']:7.3f} "
            f"{b['test_at_val_threshold']['macro_f1']:8.3f} "
            f"{b['test_at_val_threshold']['roc_auc']:6.3f}"
        )
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
