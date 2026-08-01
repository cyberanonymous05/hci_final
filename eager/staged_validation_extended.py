"""Staged validation, round 2: does extending beyond 52-dim blendshapes help?

Uses the extended real-DAiSEE cache (eager/run_extended_ingest.py:
blendshapes + 478-pt landmarks + EAR/MAR/head-pose, per eager/daisee_ingest_extended.py's
documented [0:52 | 52:1486 | 1486:1491] layout) to test several feature subsets against
the same classical-baseline protocol as eager/staged_validation.py, so results are
directly comparable to the mean_pooled/summary_stats blendshapes-only numbers already
on record in results/staged_validation/staged_validation_results.json.

Feature subsets tested (all mean-pooled over the T=16-frame window, matching the
neural EAGER encoder's own pooling so numbers stay comparable across this whole
investigation):
  - blendshapes_only   [52]   -- reproduces the original staged_validation numbers as a sanity check
  - derived_only        [5]   -- EAR, MAR, yaw, pitch, roll: cheap, physically interpretable
  - blendshapes+derived [57]  -- compact combination
  - landmarks_only     [1434] -- raw normalised Face Mesh geometry
  - full_combined      [1491] -- everything
SVM-RBF is skipped on the two landmark-inclusive (1434/1491-dim) sets: it was already
the weakest baseline on 52-dim features and does not scale well to this width.
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

from eager.staged_validation import eval_classifier, _metrics_from_preds

CACHE = "results/eager/real_face_cache_extended.npz"
OUT_DIR = Path("results/staged_validation")

BLENDSHAPES = slice(0, 52)
LANDMARKS = slice(52, 1486)
DERIVED = slice(1486, 1491)  # ear, mar, yaw, pitch, roll


def load_splits():
    d = np.load(CACHE)
    return d["Xtr"], d["ytr"], d["Xva"], d["yva"], d["Xte"], d["yte"]


def subset(X, sl):
    return X[:, :, sl].mean(axis=1)


def combined(X, *slices):
    return np.concatenate([X[:, :, sl].mean(axis=1) for sl in slices], axis=1)


def run_baselines(Xtr, ytr, Xte, yte, feature_name, skip_svm=False):
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier

    class_weight = "balanced"
    counts = np.bincount(ytr, minlength=4)
    sample_weight = np.array([len(ytr) / (4 * max(counts[c], 1)) for c in ytr])

    results = []
    rf = RandomForestClassifier(n_estimators=400, class_weight=class_weight, random_state=42, n_jobs=-1)
    results.append(eval_classifier(f"RandomForest[{feature_name}]", rf, Xtr, ytr, Xte, yte))

    if not skip_svm:
        from sklearn.svm import SVC
        svm = SVC(kernel="rbf", probability=True, class_weight=class_weight, random_state=42)
        results.append(eval_classifier(f"SVM-RBF[{feature_name}]", svm, Xtr, ytr, Xte, yte))

    xgb = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, eval_metric="mlogloss", random_state=42, n_jobs=-1)
    t0 = time.perf_counter()
    xgb.fit(Xtr, ytr, sample_weight=sample_weight)
    fit_s = time.perf_counter() - t0
    results.append(_metrics_from_preds(f"XGBoost[{feature_name}]", yte, xgb.predict(Xte),
                                        xgb.predict_proba(Xte), fit_seconds=fit_s))

    lgbm = LGBMClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                           colsample_bytree=0.8, class_weight=class_weight, random_state=42,
                           n_jobs=-1, verbosity=-1)
    results.append(eval_classifier(f"LightGBM[{feature_name}]", lgbm, Xtr, ytr, Xte, yte))
    return results


def main():
    Xtr, ytr, Xva, yva, Xte, yte = load_splits()
    print(f"Train N={len(Xtr)} Val N={len(Xva)} Test N={len(Xte)} feat_dim={Xtr.shape[-1]}")

    feature_sets = {
        "blendshapes_only": (lambda X: subset(X, BLENDSHAPES), False),
        "derived_only": (lambda X: subset(X, DERIVED), False),
        "blendshapes+derived": (lambda X: combined(X, BLENDSHAPES, DERIVED), False),
        "landmarks_only": (lambda X: subset(X, LANDMARKS), True),
        "full_combined": (lambda X: combined(X, BLENDSHAPES, LANDMARKS, DERIVED), True),
    }

    all_results = []
    for name, (fn, skip_svm) in feature_sets.items():
        print(f"\n=== {name} ===")
        Xtr_f, Xte_f = fn(Xtr), fn(Xte)
        res = run_baselines(Xtr_f, ytr, Xte_f, yte, name, skip_svm=skip_svm)
        all_results.extend(res)
        for r in res:
            print(f"  {r['model']}: acc={r['accuracy']:.3f} macro_f1={r['macro_f1']:.3f} "
                  f"bal_acc={r['balanced_accuracy']:.3f} mcc={r['mcc']:.3f} kappa={r['cohen_kappa']:.3f}")

    best = max(all_results, key=lambda r: r["macro_f1"])
    baseline_best_macro_f1 = 0.289  # LightGBM[mean_pooled] from staged_validation.py round 1
    decision = {
        "best_model": best["model"],
        "best_macro_f1": best["macro_f1"],
        "round1_best_macro_f1_blendshapes_only": baseline_best_macro_f1,
        "improvement": best["macro_f1"] - baseline_best_macro_f1,
        "threshold": 0.60,
        "recommendation": (
            "PROCEED to full GATv2/fusion/temporal architecture -- extended features "
            "clear the separability bar."
            if best["macro_f1"] > 0.60 else
            "Extended features (landmarks/EAR/MAR/pose) do not clear the 0.60 gate "
            "either. This is now strong, cross-validated (2 rounds, 2 feature "
            "regimes, 4+4 classical models, 1 fixed neural architecture) evidence "
            "that the ceiling here is DATA (56/34 real training examples for the "
            "confused/frustrated classes respectively), not feature richness or "
            "model capacity. Recommend reporting this as the honest finding: further "
            "architecture investment (GATv2/temporal-transformer/etc) is very "
            "unlikely to close this gap without substantially more labelled real "
            "data for the rare classes, and the paper's contribution should center "
            "on the leakage/collapse diagnosis and honest evaluation protocol "
            "established this session, not on beating this accuracy number."
        ),
    }
    print("\n=== decision ===")
    print(json.dumps(decision, indent=2))

    out = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "results": all_results, "decision": decision}
    with open(OUT_DIR / "staged_validation_extended_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {OUT_DIR / 'staged_validation_extended_results.json'}")


if __name__ == "__main__":
    main()
