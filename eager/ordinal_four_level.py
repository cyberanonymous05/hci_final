"""Ordinal modelling of the four-level DAiSEE task.

eager/four_level_eval.py treats the four intensity levels as unordered classes,
which throws away the fact that they are ordered: it has no way to prefer an
"off by one" error over an "off by three" one. That shows up in the reported
quadratic-weighted kappa (0.105 Engagement, 0.201 Boredom, 0.000 Confusion and
Frustration).

Two ordinal formulations are compared against that plain-multiclass baseline:

  ordinal_binary  The CORAL/Frank-Hall decomposition, without a neural network.
                  K-1 = 3 binary classifiers answer "is the level > k?" for
                  k = 0, 1, 2. Their probabilities are made monotone by a
                  cumulative-minimum, which enforces rank consistency the way
                  CORAL's shared weight vector does, and the level is read off
                  as the number of thresholds passed.

  regression      Gradient-boosted regression on the level as a real value,
                  rounded to the nearest level. Crude, but it optimises squared
                  error, which is the quantity quadratic-weighted kappa rewards.

Selection is on Validation QWK -- the metric appropriate to an ordinal task --
and Test is evaluated once.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import lightgbm  # noqa: F401  -- OpenMP registration guard, see conftest.py
import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from eager.improve_weak_dimensions import AGGREGATIONS, load_windows
from eager.per_dimension_eval import DIMENSIONS, make_lgbm

warnings.filterwarnings("ignore")

OUT_PATH = "results/eager/ordinal_four_level.json"
SEED = 42
N_LEVELS = 4


def evaluate(y: np.ndarray, pred: np.ndarray) -> dict:
    counts = np.bincount(y, minlength=N_LEVELS)
    majority = np.full_like(y, int(counts.argmax()))
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "qwk": float(cohen_kappa_score(y, pred, weights="quadratic")),
        "mae": float(np.abs(y - pred).mean()),
        "majority_accuracy": float(accuracy_score(y, majority)),
        "majority_qwk": float(cohen_kappa_score(y, majority, weights="quadratic")),
    }


def fit_multiclass(Xtr, ytr, Xs):
    m = make_lgbm()
    m.fit(Xtr, ytr)
    return [m.predict(X) for X in Xs]


def fit_ordinal_binary(Xtr, ytr, Xs):
    """Frank-Hall / CORAL decomposition with an explicit monotonicity fix.

    Independently-fitted cumulative classifiers can produce non-monotone
    P(y > k) sequences (e.g. P(y>1) exceeding P(y>0)), which is incoherent for an
    ordinal target. A running minimum enforces the rank consistency that CORAL
    obtains structurally from a shared weight vector.
    """
    cums = []
    for k in range(N_LEVELS - 1):
        target = (ytr > k).astype(int)
        if len(np.unique(target)) < 2:
            cums.append(None)
            continue
        m = make_lgbm()
        m.fit(Xtr, target)
        cums.append(m)

    outs = []
    for X in Xs:
        probs = []
        for k, m in enumerate(cums):
            p = np.zeros(len(X)) if m is None else m.predict_proba(X)[:, 1]
            probs.append(p)
        P = np.minimum.accumulate(np.column_stack(probs), axis=1)
        outs.append((P >= 0.5).sum(axis=1).astype(int))
    return outs


def fit_regression(Xtr, ytr, Xs):
    from lightgbm import LGBMRegressor
    m = LGBMRegressor(n_estimators=400, max_depth=6, learning_rate=0.05,
                      subsample=0.8, colsample_bytree=0.8, random_state=SEED,
                      n_jobs=4, verbose=-1)
    m.fit(Xtr, ytr)
    return [np.clip(np.rint(m.predict(X)), 0, N_LEVELS - 1).astype(int) for X in Xs]


METHODS = {
    "multiclass_baseline": fit_multiclass,
    "ordinal_binary": fit_ordinal_binary,
    "regression": fit_regression,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=OUT_PATH)
    args = ap.parse_args()

    data = load_windows()
    results = {}

    for dim in DIMENSIONS:
        y = {s: data[s]["labels"][dim].to_numpy().astype(int)
             for s in ("Train", "Validation", "Test")}
        attempts = []
        for agg_name, agg in AGGREGATIONS.items():
            X = {s: agg(data[s]["W"]) for s in ("Train", "Validation", "Test")}
            for method_name, fit in METHODS.items():
                t0 = time.perf_counter()
                try:
                    pred_va, pred_te = fit(
                        X["Train"], y["Train"], [X["Validation"], X["Test"]])
                except Exception as exc:
                    attempts.append({"aggregation": agg_name, "method": method_name,
                                     "error": str(exc)})
                    continue
                attempts.append({
                    "aggregation": agg_name,
                    "method": method_name,
                    "validation": evaluate(y["Validation"], pred_va),
                    "test": evaluate(y["Test"], pred_te),
                    "fit_seconds": round(time.perf_counter() - t0, 1),
                })
                a = attempts[-1]
                print(f"  {dim:12} {agg_name:9} {method_name:20} "
                      f"valQWK={a['validation']['qwk']:+.3f} "
                      f"testQWK={a['test']['qwk']:+.3f} "
                      f"testAcc={a['test']['accuracy']*100:5.2f}% "
                      f"({a['fit_seconds']}s)", flush=True)

        valid = [a for a in attempts if "error" not in a]
        best = max(valid, key=lambda a: a["validation"]["qwk"]) if valid else None
        results[dim] = {"attempts": attempts, "best_by_validation_qwk": best}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({
            "task": "four-level ordinal (0..3)",
            "protocol": "selected on Validation QWK, Test evaluated once",
            "seed": SEED,
            "dimensions": results,
        }, f, indent=2)

    hdr = (f"{'Dimension':12} {'best method':32} {'testQWK':>8} {'baseQWK':>8} "
           f"{'testAcc':>8} {'Major.':>7}")
    print("\n" + hdr)
    print("-" * len(hdr))
    for dim, r in results.items():
        b = r["best_by_validation_qwk"]
        if b is None:
            continue
        base = next((a for a in r["attempts"]
                     if a.get("method") == "multiclass_baseline"
                     and a.get("aggregation") == b["aggregation"]), None)
        t = b["test"]
        print(f"{dim:12} {b['aggregation']+'+'+b['method']:32} {t['qwk']:+8.3f} "
              f"{base['test']['qwk'] if base else float('nan'):+8.3f} "
              f"{t['accuracy']*100:7.2f}% {t['majority_accuracy']*100:6.2f}%")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
