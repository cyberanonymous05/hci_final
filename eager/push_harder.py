"""Push-harder round: exhaust the remaining legitimate levers before accepting the
data-ceiling conclusion as final.

Untried so far, all tested here:
  1. Merge Train+Validation real pools for training (Val's real rare-class clips --
     11 more confused, 14 more frustrated -- were previously spent only on
     early-stopping/model-selection, never on training). Test stays untouched.
  2. 5-fold stratified CV on the merged pool for model selection (replaces the
     single train/val split, which wastes data and gives a noisier estimate with
     these class sizes) -- CV never touches Test.
  3. SMOTE oversampling (feature-space interpolation between real minority
     neighbours) compared against the jitter approach used so far.
  4. A small LightGBM hyperparameter grid (run on defaults previously).
  5. A soft-voting ensemble of the best classical models.

Final number: best CV-selected config refit on the FULL real Train+Val pool,
evaluated ONCE on the untouched Test split.
"""
import json
import time
import warnings

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")

BLENDSHAPES = slice(0, 52)
DERIVED = slice(1486, 1491)
CACHE = "results/eager/real_face_cache_extended.npz"


def load_pool():
    d = np.load(CACHE)

    def feat(X):
        return np.concatenate([X[:, :, BLENDSHAPES], X[:, :, DERIVED]], axis=2).mean(axis=1)

    Xtr, ytr, Xva, yva, Xte, yte = d["Xtr"], d["ytr"], d["Xva"], d["yva"], d["Xte"], d["yte"]
    X_pool = np.concatenate([feat(Xtr), feat(Xva)], axis=0)
    y_pool = np.concatenate([ytr, yva], axis=0)
    X_te = feat(Xte)
    return X_pool, y_pool, X_te, yte


def jitter_oversample(X, y, rng, target):
    X_aug, y_aug = [X], [y]
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        n = len(idx)
        t = target.get(int(c))
        if t is None or n >= t:
            continue
        need = t - n
        src = X[idx[rng.integers(0, n, size=need)]]
        noise = rng.normal(0.0, 0.03, size=src.shape).astype(np.float32)
        X_aug.append(src + noise)
        y_aug.append(np.full(need, c, dtype=y.dtype))
    return np.concatenate(X_aug, axis=0), np.concatenate(y_aug, axis=0)


def smote_oversample(X, y, target):
    sm = SMOTE(sampling_strategy=target, random_state=42,
               k_neighbors=min(3, min(np.bincount(y)[np.bincount(y) > 0]) - 1))
    return sm.fit_resample(X, y)


def cv_score(model_fn, X, y, oversample_fn, n_splits=5, seed=42):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = []
    for tr_idx, va_idx in skf.split(X, y):
        Xtr, ytr = X[tr_idx], y[tr_idx]
        Xva_fold, yva_fold = X[va_idx], y[va_idx]
        if oversample_fn is not None:
            Xtr, ytr = oversample_fn(Xtr, ytr)
        model = model_fn()
        model.fit(Xtr, ytr)
        preds = model.predict(Xva_fold)
        scores.append(f1_score(yva_fold, preds, average="macro", zero_division=0))
    return float(np.mean(scores)), float(np.std(scores))


def make_lgbm(**kw):
    from lightgbm import LGBMClassifier
    defaults = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                     colsample_bytree=0.8, class_weight="balanced", random_state=42,
                     n_jobs=-1, verbosity=-1)
    defaults.update(kw)
    return lambda: LGBMClassifier(**defaults)


def make_xgb(**kw):
    from xgboost import XGBClassifier
    defaults = dict(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
                     colsample_bytree=0.8, eval_metric="mlogloss", random_state=42, n_jobs=-1)
    defaults.update(kw)
    return lambda: XGBClassifier(**defaults)


def make_rf(**kw):
    from sklearn.ensemble import RandomForestClassifier
    defaults = dict(n_estimators=400, class_weight="balanced", random_state=42, n_jobs=-1)
    defaults.update(kw)
    return lambda: RandomForestClassifier(**defaults)


def main():
    X_pool, y_pool, X_te, y_te = load_pool()
    print(f"Pool N={len(X_pool)} (Train+Val merged), Test N={len(X_te)}")
    counts = {int(k): int(v) for k, v in zip(*np.unique(y_pool, return_counts=True))}
    print("pool class counts:", counts)

    target = {2: 1023, 3: 1023}
    rng = np.random.default_rng(42)
    jitter_fn = lambda X, y: jitter_oversample(X, y, rng, target)
    smote_fn = lambda X, y: smote_oversample(X, y, target)

    results = []

    print("\n=== oversampling comparison (LightGBM default, 5-fold CV on pool) ===")
    for name, ov in [("none", None), ("jitter", jitter_fn), ("smote", smote_fn)]:
        mean_f1, std_f1 = cv_score(make_lgbm(), X_pool, y_pool, ov)
        print(f"  {name}: cv_macro_f1={mean_f1:.4f} +/- {std_f1:.4f}")
        results.append({"stage": "oversampling", "config": name, "cv_macro_f1": mean_f1, "cv_std": std_f1})

    best_ov_name = max([r for r in results if r["stage"] == "oversampling"], key=lambda r: r["cv_macro_f1"])["config"]
    best_ov_fn = {"none": None, "jitter": jitter_fn, "smote": smote_fn}[best_ov_name]
    print(f"  -> best oversampling: {best_ov_name}")

    print(f"\n=== LightGBM hyperparameter grid (oversampling={best_ov_name}) ===")
    grid = [
        dict(n_estimators=400, max_depth=6, learning_rate=0.05, num_leaves=31),
        dict(n_estimators=800, max_depth=6, learning_rate=0.03, num_leaves=31),
        dict(n_estimators=400, max_depth=4, learning_rate=0.05, num_leaves=15),
        dict(n_estimators=600, max_depth=8, learning_rate=0.02, num_leaves=63, min_child_samples=10),
        dict(n_estimators=300, max_depth=3, learning_rate=0.1, num_leaves=7),
    ]
    best_lgbm_cfg, best_lgbm_f1 = None, -1
    for cfg in grid:
        mean_f1, std_f1 = cv_score(make_lgbm(**cfg), X_pool, y_pool, best_ov_fn)
        print(f"  {cfg}: cv_macro_f1={mean_f1:.4f} +/- {std_f1:.4f}")
        results.append({"stage": "lgbm_grid", "config": cfg, "cv_macro_f1": mean_f1, "cv_std": std_f1})
        if mean_f1 > best_lgbm_f1:
            best_lgbm_f1, best_lgbm_cfg = mean_f1, cfg
    print(f"  -> best LightGBM config: {best_lgbm_cfg} (cv_macro_f1={best_lgbm_f1:.4f})")

    print(f"\n=== ensemble (soft-voting: tuned LightGBM + XGBoost + RandomForest) ===")
    from sklearn.ensemble import VotingClassifier

    def make_ensemble():
        return VotingClassifier(estimators=[
            ("lgbm", make_lgbm(**best_lgbm_cfg)()),
            ("xgb", make_xgb()()),
            ("rf", make_rf()()),
        ], voting="soft")

    ens_f1, ens_std = cv_score(make_ensemble, X_pool, y_pool, best_ov_fn)
    print(f"  ensemble: cv_macro_f1={ens_f1:.4f} +/- {ens_std:.4f}")
    results.append({"stage": "ensemble", "config": "lgbm+xgb+rf soft-voting", "cv_macro_f1": ens_f1, "cv_std": ens_std})

    candidates = [
        ("tuned_lgbm", make_lgbm(**best_lgbm_cfg), best_lgbm_f1),
        ("ensemble", make_ensemble, ens_f1),
    ]
    final_name, final_model_fn, final_cv_f1 = max(candidates, key=lambda c: c[2])
    print(f"\n=== FINAL: refit {final_name} on full Train+Val pool, evaluate once on Test ===")

    Xtr_final, ytr_final = X_pool, y_pool
    if best_ov_fn is not None:
        Xtr_final, ytr_final = best_ov_fn(X_pool, y_pool)
    final_model = final_model_fn()
    t0 = time.perf_counter()
    final_model.fit(Xtr_final, ytr_final)
    fit_s = time.perf_counter() - t0
    preds = final_model.predict(X_te)
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, matthews_corrcoef, cohen_kappa_score
    test_acc = float(accuracy_score(y_te, preds))
    test_f1 = float(f1_score(y_te, preds, average="macro", zero_division=0))
    test_bal_acc = float(balanced_accuracy_score(y_te, preds))
    test_mcc = float(matthews_corrcoef(y_te, preds))
    test_kappa = float(cohen_kappa_score(y_te, preds))
    print(f"[{final_name}] TEST acc={test_acc:.3f} macro_f1={test_f1:.3f} bal_acc={test_bal_acc:.3f} "
          f"mcc={test_mcc:.3f} kappa={test_kappa:.3f} (fit {fit_s:.1f}s)")

    out = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pool_n": len(X_pool), "pool_class_counts": counts, "test_n": len(X_te),
        "best_oversampling": best_ov_name, "best_lgbm_config": best_lgbm_cfg,
        "cv_results": results,
        "final": {
            "model": final_name, "cv_macro_f1": final_cv_f1,
            "test_accuracy": test_acc, "test_macro_f1": test_f1,
            "test_balanced_accuracy": test_bal_acc, "test_mcc": test_mcc, "test_cohen_kappa": test_kappa,
        },
        "prior_best_test_macro_f1": 0.307,
        "improvement": test_f1 - 0.307,
    }
    print("\n=== summary ===")
    print(json.dumps(out["final"], indent=2))
    print(f"improvement over prior best (0.307): {out['improvement']:+.4f}")

    with open("results/eager/push_harder_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nwrote results/eager/push_harder_results.json")


if __name__ == "__main__":
    main()
