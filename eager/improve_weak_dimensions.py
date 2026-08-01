"""Systematic improvement attempt for the weak per-dimension classifiers.

Motivation: on the DAiSEE Test split the shipped models score below a
majority-class baseline on accuracy for all four dimensions, and Confusion
(ROC-AUC 0.510, MCC -0.003) and Frustration (0.528) sit at chance. Before
concluding that the blendshape feature modality simply does not carry those
labels, the plausible modelling levers are tried here in one place.

Protocol. Every lever is selected on Validation and reported on Test. The
decision threshold in particular -- which the shipped models leave at 0.5, on
problems that are 79-95% single-class -- is chosen on Validation, never on Test.
An oracle Test-tuned threshold is also recorded, but explicitly as a labelled
upper bound to quantify headroom, not as a claimable result.

Levers, in rough order of expected value:

  1. aggregation -- the shipped pipeline mean-pools 16 frames into one vector,
     discarding all within-clip temporal variation. Boredom and frustration are
     partly *dynamic* phenomena (drooping eyelids, brow spikes), so mean+std+
     range+delta summaries are the most promising untried change.
  2. threshold   -- Validation-selected operating point instead of 0.5.
  3. algorithm   -- LightGBM variants vs RandomForest / ExtraTrees / logistic.
  4. resampling  -- class_weight vs SMOTE vs random undersampling.
  5. training set -- Train alone vs Train+Validation pooled.

Requires the feature cache (results/eager/real_face_cache_extended.npz), rebuilt
from the raw videos by eager/run_extended_ingest.py.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import lightgbm  # noqa: F401  -- OpenMP registration guard, see conftest.py
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score

from eager.per_dimension_eval import (
    BLENDSHAPES, CACHE, DERIVED, DIMENSIONS, make_lgbm, raw_levels,
)

warnings.filterwarnings("ignore")

OUT_PATH = "results/eager/improvement_attempts.json"
SEED = 42
HIGH_THRESHOLD = 2


# --------------------------------------------------------------------------
# Temporal aggregation -- lever 1
# --------------------------------------------------------------------------

def agg_mean(W: np.ndarray) -> np.ndarray:
    """Shipped baseline: mean over frames. [N,T,D] -> [N,D]."""
    return W.mean(axis=1)


def agg_mean_std(W: np.ndarray) -> np.ndarray:
    """Adds within-clip variability, which mean-pooling discards entirely."""
    return np.concatenate([W.mean(axis=1), W.std(axis=1)], axis=1)


def agg_rich(W: np.ndarray) -> np.ndarray:
    """mean, std, min, max, and mean absolute frame-to-frame delta.

    The delta term is the only one that sees ordering; the rest are permutation
    invariant. Five summaries per input channel.
    """
    d = np.abs(np.diff(W, axis=1)).mean(axis=1)
    return np.concatenate(
        [W.mean(axis=1), W.std(axis=1), W.min(axis=1), W.max(axis=1), d], axis=1
    )


AGGREGATIONS = {"mean": agg_mean, "mean_std": agg_mean_std, "rich": agg_rich}


def load_windows() -> dict:
    """Cached [N,T,1491] windows, sliced to the 57 modelled channels.

    Slicing happens before aggregation so that std/min/max/delta are computed on
    the same channels the shipped model uses, rather than on raw landmarks.
    """
    d = np.load(CACHE)
    out = {}
    for split, key in [("Train", "tr"), ("Validation", "va"), ("Test", "te")]:
        df = raw_levels(split)
        X = d[f"X{key}"]
        if len(df) != len(X):
            raise ValueError(
                f"{split}: {len(df)} label rows != {len(X)} cached windows -- "
                "alignment broken"
            )
        out[split] = {
            "W": np.concatenate([X[:, :, BLENDSHAPES], X[:, :, DERIVED]], axis=2),
            "labels": df,
        }
    return out


# --------------------------------------------------------------------------
# Model / resampling grids
# --------------------------------------------------------------------------

def candidate_models() -> dict:
    return {
        "lightgbm_default": lambda: make_lgbm(),
        "lightgbm_shallow": lambda: make_lgbm(n_estimators=300, max_depth=3, learning_rate=0.05),
        "lightgbm_deep": lambda: make_lgbm(n_estimators=800, max_depth=10, learning_rate=0.03),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=400, class_weight="balanced", random_state=SEED, n_jobs=4),
        "extra_trees": lambda: ExtraTreesClassifier(
            n_estimators=400, class_weight="balanced", random_state=SEED, n_jobs=4),
        "logistic": lambda: LogisticRegression(
            max_iter=3000, class_weight="balanced", random_state=SEED),
    }


def resamplers() -> dict:
    def smote(X, y):
        from imblearn.over_sampling import SMOTE
        k = max(1, min(5, int(np.bincount(y).min()) - 1))
        return SMOTE(random_state=SEED, k_neighbors=k).fit_resample(X, y)

    def undersample(X, y):
        from imblearn.under_sampling import RandomUnderSampler
        return RandomUnderSampler(random_state=SEED).fit_resample(X, y)

    return {"class_weight": None, "smote": smote, "undersample": undersample}


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def macro_f1(y, pred) -> float:
    return float(f1_score(y, pred, average="macro", zero_division=0))


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    grid = np.unique(np.round(np.linspace(p.min(), p.max(), 300), 4))
    return max(((macro_f1(y, (p >= t).astype(int)), float(t)) for t in grid))[1]


def score(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = (p >= threshold).astype(int)
    single = len(np.unique(y)) < 2
    return {
        "threshold": float(threshold),
        "macro_f1": macro_f1(y, pred),
        "mcc": None if single else float(matthews_corrcoef(y, pred)),
        "roc_auc": None if single else float(roc_auc_score(y, p)),
    }


def oof_probabilities(make, resample, X: np.ndarray, y: np.ndarray, n_splits: int = 5):
    """Out-of-fold probabilities over the pooled training set.

    Needed whenever Train and Validation are pooled for fitting: Validation is
    then part of the training data, so scoring or threshold-selecting on it
    measures memorisation rather than generalisation. Each fold is resampled
    independently, inside the fold, so resampling cannot leak across folds
    either.
    """
    from sklearn.model_selection import StratifiedKFold

    oof = np.zeros(len(y), dtype=float)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for tr_idx, va_idx in skf.split(X, y):
        Xtr, ytr = X[tr_idx], y[tr_idx]
        if resample is not None:
            Xtr, ytr = resample(Xtr, ytr)
        m = make()
        m.fit(Xtr, ytr)
        oof[va_idx] = m.predict_proba(X[va_idx])[:, 1]
    return oof


def run_dimension(dim: str, data: dict, pool_train_val: bool) -> dict:
    y = {
        s: (data[s]["labels"][dim].to_numpy() >= HIGH_THRESHOLD).astype(int)
        for s in ("Train", "Validation", "Test")
    }

    attempts = []
    for agg_name, agg in AGGREGATIONS.items():
        X = {s: agg(data[s]["W"]) for s in ("Train", "Validation", "Test")}
        X_fit = np.vstack([X["Train"], X["Validation"]]) if pool_train_val else X["Train"]
        y_fit = np.concatenate([y["Train"], y["Validation"]]) if pool_train_val else y["Train"]

        for model_name, make in candidate_models().items():
            for res_name, resample in resamplers().items():
                if res_name != "class_weight" and model_name == "logistic":
                    continue
                try:
                    Xf, yf = (X_fit, y_fit) if resample is None else resample(X_fit, y_fit)
                    model = make()
                    model.fit(Xf, yf)
                    p_te = model.predict_proba(X["Test"])[:, 1]
                    # Selection signal must come from data the model did not fit.
                    if pool_train_val:
                        y_sel = y_fit
                        p_sel = oof_probabilities(make, resample, X_fit, y_fit)
                    else:
                        y_sel = y["Validation"]
                        p_sel = model.predict_proba(X["Validation"])[:, 1]
                except Exception as exc:
                    attempts.append({
                        "aggregation": agg_name, "model": model_name,
                        "resampler": res_name, "error": str(exc),
                    })
                    continue

                t = best_threshold(y_sel, p_sel)
                p_va, y_va_sel = p_sel, y_sel
                attempts.append({
                    "aggregation": agg_name,
                    "model": model_name,
                    "resampler": res_name,
                    "n_features": int(X_fit.shape[1]),
                    "selection_source": "out-of-fold on Train+Validation" if pool_train_val
                                        else "held-out Validation",
                    "validation": score(y_va_sel, p_va, t),
                    "test_at_0.5": score(y["Test"], p_te, 0.5),
                    "test_at_val_threshold": score(y["Test"], p_te, t),
                    "test_oracle_threshold": score(
                        y["Test"], p_te, best_threshold(y["Test"], p_te)),
                })

    valid = [a for a in attempts if "error" not in a]
    # Selection macro-F1 decides; ties broken by Validation AUC so a config that
    # merely lands a lucky threshold does not beat one that discriminates better.
    best = max(
        valid,
        key=lambda a: (a["validation"]["macro_f1"], a["validation"]["roc_auc"] or 0.0),
    ) if valid else None
    return {
        "n_test": int(len(y["Test"])),
        "test_positive_rate": float(y["Test"].mean()),
        "n_attempts": len(attempts),
        "n_failed": len(attempts) - len(valid),
        "attempts": attempts,
        "best_by_validation": best,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=OUT_PATH)
    ap.add_argument("--dimensions", nargs="*", default=DIMENSIONS)
    ap.add_argument("--pool-train-val", action="store_true",
                    help="fit on Train+Validation (threshold still chosen on Validation)")
    args = ap.parse_args()

    data = load_windows()
    results = {d: run_dimension(d, data, args.pool_train_val) for d in args.dimensions}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({
            "protocol": (
                "Levers selected on Validation, reported on Test. The oracle "
                "threshold is a labelled upper bound, not a claimable result."
            ),
            "seed": SEED,
            "pool_train_val": args.pool_train_val,
            "dimensions": results,
        }, f, indent=2)

    print(f"\n{'Dimension':12} {'best config':42} {'valF1':>6} {'testF1':>7} {'AUC':>6} {'MCC':>7}")
    print("-" * 84)
    for d, r in results.items():
        b = r["best_by_validation"]
        if b is None:
            print(f"{d:12} -- all {r['n_attempts']} attempts failed --")
            continue
        cfg = f"{b['aggregation']}+{b['model']}+{b['resampler']}"
        t = b["test_at_val_threshold"]
        print(f"{d:12} {cfg:42} {b['validation']['macro_f1']:6.3f} "
              f"{t['macro_f1']:7.3f} {t['roc_auc']:6.3f} {t['mcc']:7.3f}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
