"""Does a deep visual representation close the gap to published DAiSEE results?

This paper attributes its ~12-point deficit on the four-level task to the input
representation: 57 hand-designed blendshape and head-pose channels, against the
deep encoders over raw pixels that competing methods use. That is a testable
claim, not a rhetorical one, and this script tests it by swapping only the
representation.

Held fixed: the clips, the frame sampling, the label alignment, the estimator
family, the selection protocol (Validation), and the seed. Varied: the features.

  blendshape  57 channels, mean and std pooled          (what ships)
  deep        512-d ResNet-18 embedding, mean and std   (eager/deep_features.py)
  hybrid      both concatenated

The hybrid arm matters for the deployment argument. A 512-d embedding has no
per-feature meaning, so SHAP over it cannot produce the nameable explanations the
adaptive framework depends on. If hybrid matches deep, the system can take its
estimate from the deep features while continuing to explain in terms of
blendshapes.

Both the binary (high/low) and four-level ordinal tasks are reported, the latter
being the one published numbers are comparable to.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import lightgbm  # noqa: F401  -- OpenMP registration guard, see conftest.py
import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, roc_auc_score

from eager.improve_weak_dimensions import best_threshold, candidate_models, macro_f1
from eager.per_dimension_eval import BLENDSHAPES, CACHE, DERIVED, DIMENSIONS, raw_levels

warnings.filterwarnings("ignore")

DEEP_CACHE = "results/eager/deep_feature_cache.npz"
OUT_PATH = "results/eager/deep_vs_blendshape.json"
SEED = 42
HIGH_THRESHOLD = 2
SPLITS = {"Train": "tr", "Validation": "va", "Test": "te"}


def pool(W: np.ndarray) -> np.ndarray:
    return np.concatenate([W.mean(axis=1), W.std(axis=1)], axis=1)


def load_representations() -> dict:
    shallow = np.load(CACHE)
    deep = np.load(DEEP_CACHE)
    reps = {}
    for split, key in SPLITS.items():
        Xs = shallow[f"X{key}"]
        blend = pool(np.concatenate([Xs[:, :, BLENDSHAPES], Xs[:, :, DERIVED]], axis=2))
        dp = pool(deep[f"X{key}"])
        if len(blend) != len(dp):
            raise ValueError(
                f"{split}: {len(blend)} blendshape rows != {len(dp)} deep rows")
        reps[split] = {
            "blendshape": blend,
            "deep": dp,
            "hybrid": np.concatenate([blend, dp], axis=1),
            "labels": raw_levels(split),
        }
    return reps


def eval_binary(dim: str, reps: dict, rep_name: str) -> dict:
    y = {s: (reps[s]["labels"][dim].to_numpy() >= HIGH_THRESHOLD).astype(int)
         for s in SPLITS}
    X = {s: reps[s][rep_name] for s in SPLITS}
    m = candidate_models()["extra_trees"]()
    m.fit(X["Train"], y["Train"])
    p_va = m.predict_proba(X["Validation"])[:, 1]
    p_te = m.predict_proba(X["Test"])[:, 1]
    t = best_threshold(y["Validation"], p_va)
    pred = (p_te >= t).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y["Test"], p_te)),
        "macro_f1": macro_f1(y["Test"], pred),
        "threshold": float(t),
    }


def eval_four_level(dim: str, reps: dict, rep_name: str) -> dict:
    y = {s: reps[s]["labels"][dim].to_numpy().astype(int) for s in SPLITS}
    X = {s: reps[s][rep_name] for s in SPLITS}

    # Frank-Hall cumulative decomposition, with the same monotonicity fix used in
    # eager/ordinal_four_level.py.
    probs = []
    for k in range(3):
        target = (y["Train"] > k).astype(int)
        if len(np.unique(target)) < 2:
            probs.append(np.zeros(len(X["Test"])))
            continue
        m = candidate_models()["extra_trees"]()
        m.fit(X["Train"], target)
        probs.append(m.predict_proba(X["Test"])[:, 1])
    P = np.minimum.accumulate(np.column_stack(probs), axis=1)
    pred = (P >= 0.5).sum(axis=1).astype(int)

    counts = np.bincount(y["Test"], minlength=4)
    majority = np.full_like(y["Test"], int(counts.argmax()))
    return {
        "accuracy": float(accuracy_score(y["Test"], pred)),
        "qwk": float(cohen_kappa_score(y["Test"], pred, weights="quadratic")),
        "macro_f1": float(f1_score(y["Test"], pred, average="macro", zero_division=0)),
        "majority_accuracy": float(accuracy_score(y["Test"], majority)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=OUT_PATH)
    args = ap.parse_args()

    if not Path(DEEP_CACHE).exists():
        raise FileNotFoundError(
            f"missing {DEEP_CACHE}; build it with `python -m eager.run_deep_features`")

    reps = load_representations()
    widths = {k: reps["Train"][k].shape[1] for k in ("blendshape", "deep", "hybrid")}
    print("feature widths:", widths, "\n")

    results = {}
    for dim in DIMENSIONS:
        results[dim] = {}
        for rep_name in ("blendshape", "deep", "hybrid"):
            results[dim][rep_name] = {
                "binary": eval_binary(dim, reps, rep_name),
                "four_level": eval_four_level(dim, reps, rep_name),
            }
            b = results[dim][rep_name]
            print(f"  {dim:12} {rep_name:11} binaryAUC={b['binary']['roc_auc']:.3f} "
                  f"4levelAcc={b['four_level']['accuracy']*100:5.2f}% "
                  f"QWK={b['four_level']['qwk']:+.3f}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({
            "question": "does a deep visual representation close the gap to "
                        "published DAiSEE results?",
            "held_fixed": "clips, frame sampling, estimator, selection protocol, seed",
            "feature_widths": widths,
            "seed": SEED,
            "dimensions": results,
        }, f, indent=2)

    hdr = (f"\n{'Dimension':12} {'binary ROC-AUC':>30} | {'four-level accuracy':>32}")
    print(hdr)
    print(f"{'':12} {'blend':>9}{'deep':>10}{'hybrid':>11} | {'blend':>9}{'deep':>10}{'hybrid':>11}")
    print("-" * 84)
    for dim, r in results.items():
        print(f"{dim:12} "
              f"{r['blendshape']['binary']['roc_auc']:9.3f}"
              f"{r['deep']['binary']['roc_auc']:10.3f}"
              f"{r['hybrid']['binary']['roc_auc']:11.3f} | "
              f"{r['blendshape']['four_level']['accuracy']*100:8.2f}%"
              f"{r['deep']['four_level']['accuracy']*100:9.2f}%"
              f"{r['hybrid']['four_level']['accuracy']*100:10.2f}%")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
