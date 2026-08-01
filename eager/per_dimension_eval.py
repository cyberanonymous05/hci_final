"""Standard per-dimension DAiSEE evaluation -- directly comparable to published
literature baselines, unlike the "dominant state" (argmax across all 4 dimensions)
label used everywhere else in this project so far.

DAiSEE ships FOUR separate ordinal intensity labels per clip (Boredom, Engagement,
Confusion, Frustration; each 0=very low .. 3=very high) that are NOT mutually
exclusive. Nearly all published DAiSEE benchmarks (the ~59-78% accuracy / ~68% F1
range found in the literature) evaluate each dimension as its own classification
task -- most commonly Engagement, since that is the dataset's headline task.

This reuses the already-cached, already-fixed real face features (no re-ingestion:
model.landmark_features / eager.daisee_ingest_extended already ran, with ZERO
dropped clips on every split, so the label CSV row order aligns exactly with the
cached [N,T,D] feature arrays by index -- verified below, not assumed).
"""
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, f1_score, balanced_accuracy_score, matthews_corrcoef, cohen_kappa_score,
)

warnings.filterwarnings("ignore")

BLENDSHAPES = slice(0, 52)
DERIVED = slice(1486, 1491)
CACHE = "results/eager/real_face_cache_extended.npz"
DIMENSIONS = ["Engagement", "Boredom", "Confusion", "Frustration"]
N_JOBS = 4  # conservative: this machine has an unrelated CPU-heavy job running


def raw_levels(split):
    df = pd.read_csv(f"data/raw/daisee/Labels/{split}Labels.csv")
    df.columns = [c.strip() for c in df.columns]
    return df


def load_features_and_dims():
    d = np.load(CACHE)

    def feat(X):
        return np.concatenate([X[:, :, BLENDSHAPES], X[:, :, DERIVED]], axis=2).mean(axis=1)

    out = {}
    for split, key in [("Train", "tr"), ("Validation", "va"), ("Test", "te")]:
        df = raw_levels(split)
        X = d[f"X{key}"]
        assert len(df) == len(X), f"{split}: label rows {len(df)} != cached features {len(X)} -- alignment broken"
        out[split] = {"X": feat(X), "labels": df}
    return out


def make_lgbm(**kw):
    from lightgbm import LGBMClassifier
    defaults = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                     colsample_bytree=0.8, class_weight="balanced", random_state=42,
                     n_jobs=N_JOBS, verbosity=-1)
    defaults.update(kw)
    return LGBMClassifier(**defaults)


def cv_and_test(X_pool, y_pool, X_te, y_te, n_splits=5, seed=42):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    cv_scores = []
    for tr_idx, va_idx in skf.split(X_pool, y_pool):
        m = make_lgbm()
        m.fit(X_pool[tr_idx], y_pool[tr_idx])
        preds = m.predict(X_pool[va_idx])
        cv_scores.append(f1_score(y_pool[va_idx], preds, average="macro", zero_division=0))

    final = make_lgbm()
    final.fit(X_pool, y_pool)
    preds = final.predict(X_te)
    return {
        "cv_macro_f1_mean": float(np.mean(cv_scores)),
        "cv_macro_f1_std": float(np.std(cv_scores)),
        "test_accuracy": float(accuracy_score(y_te, preds)),
        "test_macro_f1": float(f1_score(y_te, preds, average="macro", zero_division=0)),
        "test_balanced_accuracy": float(balanced_accuracy_score(y_te, preds)),
        "test_mcc": float(matthews_corrcoef(y_te, preds)),
        "test_cohen_kappa": float(cohen_kappa_score(y_te, preds)),
    }


def main():
    data = load_features_and_dims()
    print("alignment verified: label rows == cached feature rows on every split")

    results = {}
    for dim in DIMENSIONS:
        print(f"\n=== {dim} ===")
        y_tr = data["Train"]["labels"][dim].values.astype(np.int64)
        y_va = data["Validation"]["labels"][dim].values.astype(np.int64)
        y_te = data["Test"]["labels"][dim].values.astype(np.int64)
        X_tr, X_va, X_te = data["Train"]["X"], data["Validation"]["X"], data["Test"]["X"]

        X_pool = np.concatenate([X_tr, X_va], axis=0)
        y_pool = np.concatenate([y_tr, y_va], axis=0)
        counts_pool = {int(k): int(v) for k, v in zip(*np.unique(y_pool, return_counts=True))}
        counts_te = {int(k): int(v) for k, v in zip(*np.unique(y_te, return_counts=True))}
        print(f"  pool counts: {counts_pool}  test counts: {counts_te}")

        r_4level = cv_and_test(X_pool, y_pool, X_te, y_te)
        print(f"  4-level: test_acc={r_4level['test_accuracy']:.3f} "
              f"test_macro_f1={r_4level['test_macro_f1']:.3f} "
              f"(cv {r_4level['cv_macro_f1_mean']:.3f}+/-{r_4level['cv_macro_f1_std']:.3f})")

        # Standard binarized variant (low=0,1 vs high=2,3) -- common alternate protocol,
        # especially for Engagement where the 4-level split is extremely skewed.
        y_pool_bin = (y_pool >= 2).astype(np.int64)
        y_te_bin = (y_te >= 2).astype(np.int64)
        counts_pool_bin = {int(k): int(v) for k, v in zip(*np.unique(y_pool_bin, return_counts=True))}
        r_binary = cv_and_test(X_pool, y_pool_bin, X_te, y_te_bin)
        print(f"  binary (low vs high, pool counts {counts_pool_bin}): "
              f"test_acc={r_binary['test_accuracy']:.3f} test_macro_f1={r_binary['test_macro_f1']:.3f} "
              f"(cv {r_binary['cv_macro_f1_mean']:.3f}+/-{r_binary['cv_macro_f1_std']:.3f})")

        results[dim] = {
            "pool_counts_4level": counts_pool, "test_counts_4level": counts_te,
            "4level": r_4level,
            "pool_counts_binary": counts_pool_bin,
            "binary": r_binary,
        }

    out = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "results": results}
    with open("results/eager/per_dimension_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nwrote results/eager/per_dimension_results.json")


if __name__ == "__main__":
    main()
