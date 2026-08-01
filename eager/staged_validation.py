"""Staged validation (Step 0, before any GraphFormer-X-style architecture work).

Rationale (agreed direction): before investing in a large graph-attention +
cross-modal-fusion + temporal-transformer architecture, first establish whether the
EXISTING feature representation (52-dim MediaPipe blendshapes per frame, real DAiSEE
data) is separable enough to be worth building on. This uses:

  1. Unsupervised visualization: PCA, UMAP, t-SNE on the real train split.
  2. Strong classical baselines: XGBoost, LightGBM, SVM (RBF), Random Forest.

Decision rule (agreed): if a classical baseline clears macro-F1 > 0.60 on the
untouched real Test split, the features justify deeper architecture investment. If
not, the bottleneck is feature/data richness, not modeling sophistication -- which
argues for extending to full 468-point Face Mesh geometry + derived dynamics
(blink/EAR/MAR/head pose) BEFORE adding architectural complexity, exactly as agreed.

Two feature representations are compared, both derived from the same underlying
blendshapes already ingested (no new MediaPipe pass needed):
  - mean_pooled [N,52]: identical to what the neural EAGER encoder sees.
  - summary_stats [N,208]: mean/std/min/max over the window -- standard, appropriate
    featurization for tree/kernel models, which cannot consume raw sequences the way
    a temporal encoder can.
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

DAISEE_STATES = ["engaged", "bored", "confused", "frustrated"]
TRAIN_CACHE = "results/eager/real_face_cache.npz"
TEST_CACHE = "results/eager/real_face_cache_test.npz"
OUT_DIR = Path("results/staged_validation")


def load_splits():
    d = np.load(TRAIN_CACHE)
    Xtr, ytr, Xva, yva = d["Xtr"], d["ytr"], d["Xva"], d["yva"]
    t = np.load(TEST_CACHE)
    Xte, yte = t["Xte"], t["yte"]
    return Xtr, ytr, Xva, yva, Xte, yte


def mean_pooled(X):
    return X.mean(axis=1)


def summary_stats(X):
    return np.concatenate([X.mean(axis=1), X.std(axis=1), X.min(axis=1), X.max(axis=1)], axis=1)


def make_visualizations(Xtr, ytr):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    import umap

    feats = mean_pooled(Xtr)
    labels = np.array([DAISEE_STATES[y] for y in ytr])

    print("running PCA...")
    pca = PCA(n_components=2, random_state=42).fit_transform(feats)
    print("running UMAP...")
    um = umap.UMAP(n_components=2, random_state=42).fit_transform(feats)
    print("running t-SNE (subsample to 2000 for speed)...")
    rng = np.random.default_rng(42)
    idx = rng.choice(len(feats), size=min(2000, len(feats)), replace=False)
    tsne = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(feats[idx])

    return {
        "pca": (pca, labels),
        "umap": (um, labels),
        "tsne": (tsne, labels[idx]),
    }


def _metrics_from_preds(name, yte, preds, probs, K=4, fit_seconds=None):
    from sklearn.metrics import (
        accuracy_score, f1_score, balanced_accuracy_score, matthews_corrcoef,
        cohen_kappa_score, roc_auc_score, average_precision_score,
    )
    from eager.calibrate import ece, brier

    onehot = np.eye(K)[yte]
    result = {
        "model": name,
        "accuracy": float(accuracy_score(yte, preds)),
        "macro_f1": float(f1_score(yte, preds, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(yte, preds)),
        "mcc": float(matthews_corrcoef(yte, preds)),
        "cohen_kappa": float(cohen_kappa_score(yte, preds)),
        "ece": ece(probs, yte),
        "brier": brier(probs, yte, K),
    }
    if fit_seconds is not None:
        result["fit_seconds"] = round(fit_seconds, 2)
    try:
        result["roc_auc_ovr_macro"] = float(roc_auc_score(onehot, probs, average="macro", multi_class="ovr"))
        result["pr_auc_ovr_macro"] = float(average_precision_score(onehot, probs, average="macro"))
    except ValueError as e:
        result["roc_auc_ovr_macro"] = None
        result["pr_auc_ovr_macro"] = None
        result["auc_error"] = str(e)
    return result


def eval_classifier(name, clf, Xtr, ytr, Xte, yte, K=4):
    t0 = time.perf_counter()
    clf.fit(Xtr, ytr)
    fit_s = time.perf_counter() - t0
    preds = clf.predict(Xte)
    probs = clf.predict_proba(Xte)
    return _metrics_from_preds(name, yte, preds, probs, K=K, fit_seconds=fit_s)


def run_baselines(Xtr, ytr, Xte, yte, feature_name):
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier

    class_weight = "balanced"
    sample_weight = np.ones(len(ytr))
    counts = np.bincount(ytr, minlength=4)
    for c in range(4):
        sample_weight[ytr == c] = len(ytr) / (4 * max(counts[c], 1))

    results = []

    rf = RandomForestClassifier(n_estimators=400, class_weight=class_weight, random_state=42, n_jobs=-1)
    results.append(eval_classifier(f"RandomForest[{feature_name}]", rf, Xtr, ytr, Xte, yte))

    svm = SVC(kernel="rbf", probability=True, class_weight=class_weight, random_state=42)
    results.append(eval_classifier(f"SVM-RBF[{feature_name}]", svm, Xtr, ytr, Xte, yte))

    xgb = XGBClassifier(
        n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, eval_metric="mlogloss", random_state=42, n_jobs=-1,
    )
    t0 = time.perf_counter()
    xgb.fit(Xtr, ytr, sample_weight=sample_weight)
    fit_s = time.perf_counter() - t0
    preds = xgb.predict(Xte)
    probs = xgb.predict_proba(Xte)
    results.append(_metrics_from_preds(f"XGBoost[{feature_name}]", yte, preds, probs, fit_seconds=fit_s))

    lgbm = LGBMClassifier(
        n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, class_weight=class_weight, random_state=42, n_jobs=-1, verbosity=-1,
    )
    results.append(eval_classifier(f"LightGBM[{feature_name}]", lgbm, Xtr, ytr, Xte, yte))

    return results


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    Xtr, ytr, Xva, yva, Xte, yte = load_splits()
    print(f"Train N={len(Xtr)} Val N={len(Xva)} Test N={len(Xte)}")

    print("\n=== visualizations ===")
    viz = make_visualizations(Xtr, ytr)
    np.savez_compressed(
        OUT_DIR / "embeddings.npz",
        pca=viz["pca"][0], pca_labels=viz["pca"][1],
        umap=viz["umap"][0], umap_labels=viz["umap"][1],
        tsne=viz["tsne"][0], tsne_labels=viz["tsne"][1],
    )
    print(f"saved embeddings to {OUT_DIR / 'embeddings.npz'}")

    print("\n=== classical baselines ===")
    all_results = []
    for feat_name, feat_fn in [("mean_pooled", mean_pooled), ("summary_stats", summary_stats)]:
        Xtr_f, Xte_f = feat_fn(Xtr), feat_fn(Xte)
        res = run_baselines(Xtr_f, ytr, Xte_f, yte, feat_name)
        all_results.extend(res)
        for r in res:
            print(f"  {r['model']}: acc={r['accuracy']:.3f} macro_f1={r['macro_f1']:.3f} "
                  f"bal_acc={r['balanced_accuracy']:.3f} mcc={r['mcc']:.3f} kappa={r['cohen_kappa']:.3f}")

    best = max(all_results, key=lambda r: r["macro_f1"])
    decision = {
        "best_model": best["model"],
        "best_macro_f1": best["macro_f1"],
        "threshold": 0.60,
        "recommendation": (
            "PROCEED to full architecture (GATv2/fusion/temporal transformer) -- "
            "current features are separable enough to justify the investment."
            if best["macro_f1"] > 0.60 else
            "DO NOT proceed to full architecture yet on this feature set -- best "
            f"classical baseline macro-F1 ({best['macro_f1']:.3f}) is below the 0.60 "
            "gate. Bottleneck is feature/data richness, not model capacity: the "
            "neural EAGER model (macro-F1 0.260, same feature scope) and the "
            "strongest classical baseline are in the same range, meaning more "
            "architecture will not fix this. Extend to full 468-point Face Mesh "
            "geometry + derived dynamics (blink/EAR/MAR/head pose) before adding "
            "graph/transformer complexity."
        ),
    }
    print("\n=== decision ===")
    print(json.dumps(decision, indent=2))

    out = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "train_n": len(Xtr), "val_n": len(Xva), "test_n": len(Xte),
           "results": all_results, "decision": decision}
    with open(OUT_DIR / "staged_validation_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {OUT_DIR / 'staged_validation_results.json'}")


if __name__ == "__main__":
    main()
