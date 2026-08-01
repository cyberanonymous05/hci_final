"""Four-level DAiSEE evaluation, directly comparable to published benchmarks.

Every accuracy figure in the DAiSEE literature we are aware of is for the
dataset's native four-level ordinal task (very low / low / high / very high),
usually on Engagement. This paper's models are binary (high = level >= 2), and a
binary accuracy is not comparable to a four-way one -- it is an easier problem
with a different chance rate. Reporting the two side by side without saying so
would overstate our results substantially.

This script therefore evaluates the same features and the same model families on
the four-level task, so the comparison table in the paper is like-for-like. It
also reports the majority-class rate for the four-level task, which is the
baseline any published number should be read against.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm  # noqa: F401  -- OpenMP registration guard, see conftest.py
import numpy as np
from sklearn.metrics import (
    accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
)

from eager.improve_weak_dimensions import (
    AGGREGATIONS, candidate_models, load_windows, resamplers,
)
from eager.per_dimension_eval import DIMENSIONS

OUT_PATH = "results/eager/four_level_eval.json"
SEED = 42


def evaluate(y: np.ndarray, pred: np.ndarray) -> dict:
    counts = np.bincount(y, minlength=4)
    majority = np.full_like(y, int(counts.argmax()))
    return {
        "n": int(len(y)),
        "class_counts": counts.tolist(),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        # Quadratic weights: an ordinal task should not treat "off by one" and
        # "off by three" as the same error.
        "qwk": float(cohen_kappa_score(y, pred, weights="quadratic")),
        "majority_accuracy": float(accuracy_score(y, majority)),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1, 2, 3]).tolist(),
    }


def run_dimension(dim: str, data: dict) -> dict:
    y = {s: data[s]["labels"][dim].to_numpy().astype(int)
         for s in ("Train", "Validation", "Test")}

    attempts = []
    for agg_name, agg in AGGREGATIONS.items():
        X = {s: agg(data[s]["W"]) for s in ("Train", "Validation", "Test")}
        for model_name, make in candidate_models().items():
            for res_name, resample in resamplers().items():
                if res_name != "class_weight" and model_name == "logistic":
                    continue
                try:
                    Xf, yf = ((X["Train"], y["Train"]) if resample is None
                              else resample(X["Train"], y["Train"]))
                    model = make()
                    model.fit(Xf, yf)
                    va = evaluate(y["Validation"], model.predict(X["Validation"]))
                    te = evaluate(y["Test"], model.predict(X["Test"]))
                except Exception as exc:
                    attempts.append({"aggregation": agg_name, "model": model_name,
                                     "resampler": res_name, "error": str(exc)})
                    continue
                attempts.append({
                    "aggregation": agg_name, "model": model_name,
                    "resampler": res_name, "validation": va, "test": te,
                })

    valid = [a for a in attempts if "error" not in a]
    # Selected on Validation accuracy, since accuracy is what the literature
    # reports for this task.
    best = max(valid, key=lambda a: a["validation"]["accuracy"]) if valid else None
    return {"attempts": attempts, "best_by_validation": best}


def main() -> None:
    t0 = time.perf_counter()
    data = load_windows()
    results = {d: run_dimension(d, data) for d in DIMENSIONS}

    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump({
            "task": "four-level ordinal (0=very low .. 3=very high), as in the "
                    "published DAiSEE benchmarks",
            "protocol": "selected on Validation accuracy, Test evaluated once",
            "seed": SEED,
            "dimensions": results,
        }, f, indent=2)

    hdr = f"{'Dimension':12} {'config':38} {'TestAcc':>8} {'Major.':>7} {'MacroF1':>8} {'QWK':>7}"
    print(hdr)
    print("-" * len(hdr))
    for d, r in results.items():
        b = r["best_by_validation"]
        if b is None:
            print(f"{d:12} -- no successful configuration --")
            continue
        t = b["test"]
        cfg = f"{b['aggregation']}+{b['model']}+{b['resampler']}"
        print(f"{d:12} {cfg:38} {t['accuracy']*100:7.2f}% {t['majority_accuracy']*100:6.2f}% "
              f"{t['macro_f1']:8.3f} {t['qwk']:7.3f}")
    print(f"\nwrote {OUT_PATH}  ({time.perf_counter()-t0:.0f}s)")


if __name__ == "__main__":
    main()
