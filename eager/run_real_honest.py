"""Honest real-data pipeline: public dataset (DAiSEE) + synthetic augmentation
used correctly (perturbation of real examples to fix class imbalance), with no
label-conditioned shortcut modalities.

Data strategy:
  - Public dataset: real DAiSEE face windows (MediaPipe blendshapes), ingested via
    eager.daisee_ingest.build_split, cached in results/eager/real_face_cache.npz.
  - Model input: face + 3 face-derived proxies (gaze/blink/headpose) only. The
    typing/mouse/scroll streams are dropped entirely -- eager/streams.py generates
    them as a direct function of the ground-truth label (gen_behavior(state, ...)),
    which leaks the answer and makes accuracy numbers meaningless regardless of
    whether the real face data carries signal (see results/eager/real_ablation.json).
  - Synthetic augmentation: DAiSEE's real train split is severely imbalanced
    (engaged 4245 / bored 1023 / confused 56 / frustrated 34). Rather than inventing
    label-conditioned data from scratch, we oversample the two rare classes by
    perturbing REAL windows from those classes (gaussian jitter + small circular
    time-shift), which is standard, defensible augmentation: it amplifies real
    signal instead of replacing it.

Trains/evaluates on real DAiSEE Validation (untouched, no augmentation) and reports
accuracy/macro-F1/ECE for a fair comparison against the leaky and face-only-effective
numbers in real_ablation.json.
"""
import json
import os
import numpy as np
import torch

from model.config import load_config
from eager.daisee_ingest import build_split
from eager.model import EagerModel
from eager.edl import edl_loss
from eager.eval_eager import evaluate
from eager.edl import to_alpha
from eager.calibrate import ece, apply_temperature, fit_temperature

CACHE = "results/eager/real_face_cache.npz"
REAL_MODALITIES = ["face", "gaze", "blink", "headpose"]


def face_to_modalities(face_window):
    face = face_window.astype(np.float32)
    return {
        "face": face,
        "gaze": face[:, [11, 12]],
        "blink": face[:, [9]],
        "headpose": face[:, [0, 1, 2]],
    }


def jitter_augment(window, rng, noise_std=0.02, max_shift=2):
    """Perturb a real [T,52] blendshape window: small gaussian jitter + circular
    time-shift. Keeps the window's real structure; just adds controlled variety
    so oversampled rare-class copies are not exact duplicates."""
    T = window.shape[0]
    shift = int(rng.integers(-max_shift, max_shift + 1))
    shifted = np.roll(window, shift, axis=0)
    noised = shifted + rng.normal(0.0, noise_std, size=window.shape).astype(np.float32)
    return np.clip(noised, 0.0, 1.0).astype(np.float32)


def oversample_rare_classes(X_face, y, rng, target_per_class):
    """Return augmented (X_face, y) with rare classes (below target_per_class)
    boosted via jitter_augment on real examples of that class."""
    X_aug, y_aug = [list(X_face)], [list(y)]
    by_class = {}
    for i, lab in enumerate(y):
        by_class.setdefault(int(lab), []).append(i)
    for lab, idxs in by_class.items():
        n = len(idxs)
        target = target_per_class.get(lab)
        if target is None or n >= target:
            continue
        need = target - n
        extra_X, extra_y = [], []
        for _ in range(need):
            src = X_face[idxs[int(rng.integers(0, n))]]
            extra_X.append(jitter_augment(src, rng))
            extra_y.append(lab)
        X_aug.append(extra_X)
        y_aug.append(extra_y)
    X_out = np.concatenate([np.asarray(x) for x in X_aug], axis=0)
    y_out = np.concatenate([np.asarray(x) for x in y_aug], axis=0)
    return X_out.astype(np.float32), y_out.astype(np.int64)


def build_windows(X_face, y):
    per_mod = {m: [] for m in REAL_MODALITIES}
    for i in range(len(X_face)):
        s = face_to_modalities(X_face[i])
        for m in REAL_MODALITIES:
            per_mod[m].append(s[m])
    windows = {m: torch.from_numpy(np.stack(v).astype(np.float32)) for m, v in per_mod.items()}
    return windows, torch.from_numpy(np.asarray(y, dtype=np.int64))


def train_real_only(windows, y, cfg, va_windows=None, va_y=None, epochs=300, eval_every=10):
    """Trains with validation-based checkpoint selection (best macro-F1) when a
    validation split is given -- with only 300 augmented rare-class train examples
    behind ~86% of the diversity coming from jitter of a few dozen source clips,
    picking a fixed epoch count off train-set convergence alone overfits (verified:
    train acc keeps climbing past epoch 100 while val macro-F1 peaks around there
    and then degrades). Falls back to plain fixed-epoch training if no val split
    is given."""
    ec = cfg["eager"]
    torch.manual_seed(cfg["seed"])
    K = len(ec["states"])
    feat_dims = {m: ec["feat_dims"][m] for m in REAL_MODALITIES}
    model = EagerModel(feat_dims, ec["d_model"], K)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    onehot = torch.eye(K)[y]
    best_f1, best_state, best_epoch = -1.0, None, -1
    for epoch in range(epochs):
        model.train()
        klw = min(1.0, epoch / max(1, ec["kl_anneal_epochs"]))
        opt.zero_grad()
        out = model(windows)
        loss = edl_loss(out["fused_evidence"], onehot, K, kl_weight=klw)
        ds = sum(edl_loss(out["per_modality_evidence"][m], onehot, K, kl_weight=klw)
                 for m in model.modalities) / len(model.modalities)
        loss = loss + ec["deep_sup_beta"] * ds
        loss.backward()
        opt.step()
        if va_windows is not None and (epoch % eval_every == 0 or epoch == epochs - 1):
            m = evaluate(model, va_windows, va_y, K=K)
            if m["macro_f1"] > best_f1:
                best_f1 = m["macro_f1"]
                best_epoch = epoch
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"early-stopped at epoch {best_epoch} (val macro_f1={best_f1:.3f})")
    return model


def get_test_split(cfg):
    """Real DAiSEE Test split -- untouched by training or early-stopping selection,
    used only for the final reported number."""
    test_cache = "results/eager/real_face_cache_test.npz"
    if os.path.exists(test_cache):
        d = np.load(test_cache)
        return d["Xte"], d["yte"]
    ec = cfg["eager"]
    Xte, yte, rep = build_split(ec["paths"]["daisee_dir"], "Test", T=ec["window"])
    print("test ingest report:", rep)
    np.savez_compressed(test_cache, Xte=Xte, yte=yte)
    return Xte, yte


def main():
    cfg = load_config()
    if not os.path.exists(CACHE):
        raise SystemExit(f"missing {CACHE} -- run eager.run_real_ablation first to build it")
    d = np.load(CACHE)
    Xtr, ytr, Xva, yva = d["Xtr"], d["ytr"], d["Xva"], d["yva"]
    Xte, yte = get_test_split(cfg)

    rng = np.random.default_rng(cfg["seed"])
    counts = {int(k): int(v) for k, v in zip(*np.unique(ytr, return_counts=True))}
    print("train class counts (real):", counts)

    # Oversample rare classes up to the boredom class count (1023) via jitter of
    # real examples -- not full balance with 'engaged' (4245), which would mean
    # ~76x replication of only 34 source frustrated clips and risk memorization.
    target = {2: 1023, 3: 1023}  # confused, frustrated -> match 'bored' count
    Xtr_aug, ytr_aug = oversample_rare_classes(Xtr, ytr, rng, target)
    counts_aug = {int(k): int(v) for k, v in zip(*np.unique(ytr_aug, return_counts=True))}
    print("train class counts (augmented):", counts_aug)

    tr_w, tr_y = build_windows(Xtr_aug, ytr_aug)
    va_w, va_y = build_windows(Xva, yva)
    te_w, te_y = build_windows(Xte, yte)

    # Validation drives early-stopping checkpoint selection; Test (untouched by
    # training or selection) is the only number that goes in the final report.
    model = train_real_only(tr_w, tr_y, cfg, va_windows=va_w, va_y=va_y, epochs=300)
    K = len(cfg["eager"]["states"])
    val_metrics = evaluate(model, va_w, va_y, K=K)
    test_metrics = evaluate(model, te_w, te_y, K=K)

    model.eval()
    with torch.no_grad():
        va_out = model(va_w)
        te_out = model(te_w)
    va_logits = np.log(to_alpha(va_out["fused_evidence"]).numpy())
    va_labels = va_y.numpy()
    Temp = fit_temperature(va_logits, va_labels)  # calibrated on val only
    te_logits = np.log(to_alpha(te_out["fused_evidence"]).numpy())
    te_probs = te_out["prob"].numpy()
    te_labels = te_y.numpy()
    te_cal_probs = apply_temperature(te_logits, Temp)

    result = {
        "variant": "real-only (face/gaze/blink/headpose) + rare-class synthetic augmentation + val-early-stopping",
        "train_counts_real": counts,
        "train_counts_augmented": counts_aug,
        "val_accuracy": val_metrics["accuracy"],
        "val_macro_f1": val_metrics["macro_f1"],
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_ece_before": ece(te_probs, te_labels),
        "test_ece_after": ece(te_cal_probs, te_labels),
        "test_brier": test_metrics["brier"],
        "temperature_fit_on_val": float(Temp),
    }
    print(f"[honest+aug] val_acc={result['val_accuracy']:.3f} val_f1={result['val_macro_f1']:.3f} | "
          f"TEST acc={result['test_accuracy']:.3f} f1={result['test_macro_f1']:.3f} "
          f"ece={result['test_ece_before']:.3f}->{result['test_ece_after']:.3f}")

    with open("results/eager/real_honest_augmented.json", "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
