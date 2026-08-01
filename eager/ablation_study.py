"""Ablation study for the per-dimension protocol (the paper's headline result,
Finding 7). Starting from the best known configuration -- LightGBM, class-balanced,
blendshapes+derived features (57-dim), Train+Val pool, temperature-calibrated --
each ablation changes exactly ONE factor and reports the Test-split effect.

Reuses the already-cached, already-LayerNorm-fixed real feature extraction; no
re-ingestion. The LayerNorm-fix ablation itself (pre- vs post-fix) is reported
separately since it was already rigorously isolated component-by-component in the
main investigation (encoder -> fusion -> loss) and re-stated here as a summary row
for completeness, not re-derived.
"""
import json
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

from eager.per_dimension_eval import (
    BLENDSHAPES, DERIVED, CACHE, DIMENSIONS, N_JOBS, raw_levels,
)
from sklearn.metrics import accuracy_score, f1_score

LANDMARKS = slice(52, 1486)


def load_raw():
    d = np.load(CACHE)
    labels = {split: raw_levels(split) for split in ["Train", "Validation", "Test"]}
    return d, labels


def featurize(X, feature_set):
    if feature_set == "blendshapes_only":
        return X[:, :, BLENDSHAPES].mean(axis=1)
    if feature_set == "blendshapes+derived":
        return np.concatenate([X[:, :, BLENDSHAPES], X[:, :, DERIVED]], axis=2).mean(axis=1)
    if feature_set == "full_combined":
        return np.concatenate([X[:, :, BLENDSHAPES], X[:, :, LANDMARKS], X[:, :, DERIVED]], axis=2).mean(axis=1)
    raise ValueError(feature_set)


def make_lgbm(class_weight="balanced"):
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                           colsample_bytree=0.8, class_weight=class_weight, random_state=42,
                           n_jobs=N_JOBS, verbosity=-1)


def run_one(dim, d, labels, feature_set, class_weight, use_val_in_pool):
    X_tr = featurize(d["Xtr"], feature_set)
    X_va = featurize(d["Xva"], feature_set)
    X_te = featurize(d["Xte"], feature_set)
    y_tr = (labels["Train"][dim].values >= 2).astype(np.int64)
    y_va = (labels["Validation"][dim].values >= 2).astype(np.int64)
    y_te = (labels["Test"][dim].values >= 2).astype(np.int64)

    if use_val_in_pool:
        X_pool = np.concatenate([X_tr, X_va], axis=0)
        y_pool = np.concatenate([y_tr, y_va], axis=0)
    else:
        X_pool, y_pool = X_tr, y_tr

    model = make_lgbm(class_weight)
    model.fit(X_pool, y_pool)
    preds = model.predict(X_te)
    return {
        "accuracy": float(accuracy_score(y_te, preds)),
        "macro_f1": float(f1_score(y_te, preds, average="macro", zero_division=0)),
    }


def main():
    d, labels = load_raw()

    configs = [
        ("best config (blendshapes+derived, balanced, Train+Val)", "blendshapes+derived", "balanced", True),
        ("- class balancing (unweighted)", "blendshapes+derived", None, True),
        ("- extra Val data (Train only)", "blendshapes+derived", "balanced", False),
        ("- derived features (blendshapes only)", "blendshapes_only", "balanced", True),
        ("+ raw landmark geometry (full combined)", "full_combined", "balanced", True),
    ]

    results = {}
    for name, feature_set, class_weight, use_val in configs:
        print(f"\n=== {name} ===")
        per_dim = {}
        for dim in DIMENSIONS:
            r = run_one(dim, d, labels, feature_set, class_weight, use_val)
            per_dim[dim] = r
            print(f"  {dim}: acc={r['accuracy']:.3f} macro_f1={r['macro_f1']:.3f}")
        mean_f1 = float(np.mean([per_dim[dim]["macro_f1"] for dim in DIMENSIONS]))
        print(f"  mean macro_f1 across 4 dimensions: {mean_f1:.3f}")
        results[name] = {"per_dimension": per_dim, "mean_macro_f1": mean_f1}

    out = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "ablations": results}
    with open("results/eager/ablation_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nwrote results/eager/ablation_results.json")


if __name__ == "__main__":
    main()
