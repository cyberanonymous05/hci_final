"""Grid over feature source, in addition to aggregation / estimator / rebalancing.

eager/improve_weak_dimensions.py sliced the cached [N, T, 1491] windows down to
the 57 channels the shipped models use (52 blendshapes + 5 derived), so the 1,434
raw landmark-geometry channels were never searched. Blendshape coefficients are a
lossy, hand-designed projection of the face mesh; whether that projection keeps
what each dimension needs is an empirical question, and it is answered per
dimension here rather than assumed.

Feature sources:
  blend57    52 blendshapes + EAR/MAR/yaw/pitch/roll        (what ships today)
  landmarks  478 normalised mesh points, flattened          (1,434 channels)
  combined   both                                           (1,491 channels)

Selection is on held-out Validation; Test is evaluated once. The estimator grid
is trimmed relative to improve_weak_dimensions because the landmark sources are
25x wider and fits are correspondingly slower.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import lightgbm  # noqa: F401  -- OpenMP registration guard, see conftest.py
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score

from eager.improve_weak_dimensions import best_threshold, score
from eager.per_dimension_eval import CACHE, DIMENSIONS, make_lgbm, raw_levels

warnings.filterwarnings("ignore")

OUT_PATH = "results/eager/feature_source_grid.json"
SEED = 42
HIGH_THRESHOLD = 2

SOURCES = {
    "blend57":   [slice(0, 52), slice(1486, 1491)],
    "landmarks": [slice(52, 1486)],
    "combined":  [slice(0, 1491)],
}


def load_source(d, split_key: str, source: str) -> np.ndarray:
    X = d[f"X{split_key}"]
    return np.concatenate([X[:, :, s] for s in SOURCES[source]], axis=2)


def aggregate(W: np.ndarray, how: str) -> np.ndarray:
    if how == "mean":
        return W.mean(axis=1)
    if how == "mean_std":
        return np.concatenate([W.mean(axis=1), W.std(axis=1)], axis=1)
    raise ValueError(how)


def estimators() -> dict:
    return {
        "lightgbm": lambda: make_lgbm(),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=4),
        "extra_trees": lambda: ExtraTreesClassifier(
            n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=4),
    }


def rebalancers() -> dict:
    def smote(X, y):
        from imblearn.over_sampling import SMOTE
        k = max(1, min(5, int(np.bincount(y).min()) - 1))
        return SMOTE(random_state=SEED, k_neighbors=k).fit_resample(X, y)
    return {"class_weight": None, "smote": smote}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=OUT_PATH)
    args = ap.parse_args()

    d = np.load(CACHE)
    labels = {s: raw_levels(s) for s in ("Train", "Validation", "Test")}
    keys = {"Train": "tr", "Validation": "va", "Test": "te"}

    results = {}
    for dim in DIMENSIONS:
        y = {s: (labels[s][dim].to_numpy() >= HIGH_THRESHOLD).astype(int)
             for s in keys}
        attempts = []

        for source in SOURCES:
            W = {s: load_source(d, k, source) for s, k in keys.items()}
            for how in ("mean", "mean_std"):
                X = {s: aggregate(W[s], how) for s in keys}
                for est_name, make in estimators().items():
                    for reb_name, reb in rebalancers().items():
                        t0 = time.perf_counter()
                        try:
                            Xf, yf = ((X["Train"], y["Train"]) if reb is None
                                      else reb(X["Train"], y["Train"]))
                            model = make()
                            model.fit(Xf, yf)
                            p_va = model.predict_proba(X["Validation"])[:, 1]
                            p_te = model.predict_proba(X["Test"])[:, 1]
                        except Exception as exc:
                            attempts.append({
                                "source": source, "aggregation": how,
                                "estimator": est_name, "rebalancer": reb_name,
                                "error": str(exc)})
                            continue
                        t = best_threshold(y["Validation"], p_va)
                        attempts.append({
                            "source": source, "aggregation": how,
                            "estimator": est_name, "rebalancer": reb_name,
                            "n_features": int(X["Train"].shape[1]),
                            "validation": score(y["Validation"], p_va, t),
                            "test": score(y["Test"], p_te, t),
                            "fit_seconds": round(time.perf_counter() - t0, 1),
                        })
                        a = attempts[-1]
                        print(f"  {dim:12} {source:10} {how:9} {est_name:14} "
                              f"{reb_name:13} valF1={a['validation']['macro_f1']:.3f} "
                              f"testAUC={a['test']['roc_auc']:.3f} "
                              f"({a['fit_seconds']}s)", flush=True)

        valid = [a for a in attempts if "error" not in a]
        best = max(valid, key=lambda a: (a["validation"]["macro_f1"],
                                         a["validation"]["roc_auc"] or 0.0)) if valid else None
        results[dim] = {"attempts": attempts, "best_by_validation": best}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({
            "protocol": "selected on Validation, Test evaluated once",
            "sources": {k: str(v) for k, v in SOURCES.items()},
            "seed": SEED,
            "dimensions": results,
        }, f, indent=2)

    print(f"\n{'Dimension':12} {'best source+config':46} {'valF1':>6} {'testAUC':>8} {'testMCC':>8}")
    print("-" * 84)
    for dim, r in results.items():
        b = r["best_by_validation"]
        if b is None:
            continue
        cfg = f"{b['source']}+{b['aggregation']}+{b['estimator']}+{b['rebalancer']}"
        print(f"{dim:12} {cfg:46} {b['validation']['macro_f1']:6.3f} "
              f"{b['test']['roc_auc']:8.3f} {b['test']['mcc']:8.3f}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
