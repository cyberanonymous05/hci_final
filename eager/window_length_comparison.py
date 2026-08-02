"""Does sampling more frames per clip help?

The shipped cache takes 16 evenly-spaced frames from each ~10 s clip -- roughly
5% of the available frames. Engagement's selected configuration uses a temporal
standard-deviation feature, so within-clip dynamics demonstrably carry signal,
which makes the sampling rate worth testing rather than assuming.

Compares T=16 against T=32 with everything else held fixed: same clips, same
label alignment, same aggregations, same estimators, same seed. Selection is on
Validation; Test is evaluated once.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import lightgbm  # noqa: F401  -- OpenMP registration guard, see conftest.py
import numpy as np

from eager.improve_weak_dimensions import (
    AGGREGATIONS, best_threshold, candidate_models, score,
)
from eager.per_dimension_eval import BLENDSHAPES, DERIVED, DIMENSIONS, raw_levels

warnings.filterwarnings("ignore")

CACHES = {
    16: "results/eager/real_face_cache_extended.npz",
    32: "results/eager/real_face_cache_T32.npz",
}
OUT_PATH = "results/eager/window_length_comparison.json"
SEED = 42
HIGH_THRESHOLD = 2
ESTIMATORS = ("lightgbm_default", "extra_trees", "random_forest")


def load(cache_path: str) -> dict:
    d = np.load(cache_path)
    out = {}
    for split, key in [("Train", "tr"), ("Validation", "va"), ("Test", "te")]:
        df = raw_levels(split)
        X = d[f"X{key}"]
        if len(df) != len(X):
            raise ValueError(
                f"{cache_path} {split}: {len(df)} labels != {len(X)} windows")
        out[split] = {
            "W": np.concatenate([X[:, :, BLENDSHAPES], X[:, :, DERIVED]], axis=2),
            "labels": df,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=OUT_PATH)
    args = ap.parse_args()

    missing = [p for p in CACHES.values() if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(
            f"missing cache(s): {missing}. Build with eager/run_extended_ingest.py "
            "and eager/run_ingest_T32.py")

    data = {T: load(p) for T, p in CACHES.items()}
    models = candidate_models()
    results = {}

    for dim in DIMENSIONS:
        per_T = {}
        for T, dat in data.items():
            y = {s: (dat[s]["labels"][dim].to_numpy() >= HIGH_THRESHOLD).astype(int)
                 for s in ("Train", "Validation", "Test")}
            attempts = []
            for agg_name, agg in AGGREGATIONS.items():
                X = {s: agg(dat[s]["W"]) for s in y}
                for est in ESTIMATORS:
                    try:
                        m = models[est]()
                        m.fit(X["Train"], y["Train"])
                        p_va = m.predict_proba(X["Validation"])[:, 1]
                        p_te = m.predict_proba(X["Test"])[:, 1]
                    except Exception as exc:
                        attempts.append({"aggregation": agg_name, "estimator": est,
                                         "error": str(exc)})
                        continue
                    t = best_threshold(y["Validation"], p_va)
                    attempts.append({
                        "aggregation": agg_name, "estimator": est,
                        "validation": score(y["Validation"], p_va, t),
                        "test": score(y["Test"], p_te, t),
                    })
            valid = [a for a in attempts if "error" not in a]
            best = max(valid, key=lambda a: a["validation"]["macro_f1"]) if valid else None
            per_T[T] = {"attempts": attempts, "best_by_validation": best}
        results[dim] = per_T
        a, b = per_T[16]["best_by_validation"], per_T[32]["best_by_validation"]
        if a and b:
            print(f"  {dim:12} T16 AUC={a['test']['roc_auc']:.3f} "
                  f"T32 AUC={b['test']['roc_auc']:.3f}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({
            "protocol": "selected on Validation, Test evaluated once; T=16 vs T=32",
            "seed": SEED,
            "dimensions": {d: {str(k): v for k, v in p.items()}
                           for d, p in results.items()},
        }, f, indent=2)

    hdr = (f"{'Dimension':12} {'T=16 AUC':>9} {'T=32 AUC':>9} {'delta':>7} | "
           f"{'T=16 F1':>8} {'T=32 F1':>8} {'delta':>7}")
    print("\n" + hdr)
    print("-" * len(hdr))
    for dim, per_T in results.items():
        a, b = per_T[16]["best_by_validation"], per_T[32]["best_by_validation"]
        if not a or not b:
            continue
        a16, a32 = a["test"]["roc_auc"], b["test"]["roc_auc"]
        f16, f32 = a["test"]["macro_f1"], b["test"]["macro_f1"]
        print(f"{dim:12} {a16:9.3f} {a32:9.3f} {a32-a16:+7.3f} | "
              f"{f16:8.3f} {f32:8.3f} {f32-f16:+7.3f}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
