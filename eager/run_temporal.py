"""Temporal modeling test: does consuming the raw 16-frame sequence (instead of
mean-pooling it away, as every prior model in this investigation did -- both the
classical baselines and the neural EAGER encoder) recover signal on real DAiSEE data?

Two small architectures tested, both over the same [T=16, 57] per-clip sequence
(52-dim blendshapes + EAR/MAR/yaw/pitch/roll -- the best classical feature
combination found in staged validation):
  - BiLSTM: single-layer bidirectional LSTM, mean-pooled hidden states -> classifier.
  - Temporal Transformer: 2-layer transformer encoder + learned positional embedding,
    mean-pooled -> classifier (the specific architecture piece named in the original
    proposal).

Training additions not yet tested in this investigation, all standard/legitimate for
this tiny, noisy, imbalanced real-data regime:
  - AdamW + cosine LR schedule with linear warmup (vs. plain Adam + fixed LR used
    everywhere else so far).
  - Label smoothing (0.1) as an additional regularizer against the tiny rare classes.

Same honest protocol as eager/run_real_honest.py: real DAiSEE Train/Validation/Test
(official, subject-disjoint), rare classes (confused/frustrated) oversampled via
jitter of real examples (not label-conditioned synthesis), validation-based
early-stopping on macro-F1, final number reported on the untouched Test split only.
"""
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, accuracy_score

from model.config import load_config
from eager.run_real_honest import oversample_rare_classes
from eager.calibrate import ece, brier

EXTENDED_CACHE = "results/eager/real_face_cache_extended.npz"
BLENDSHAPES = slice(0, 52)
DERIVED = slice(1486, 1491)
FEAT_DIM = 57
K = 4
STATES = ["engaged", "bored", "confused", "frustrated"]


def load_seq_splits():
    d = np.load(EXTENDED_CACHE)

    def sel(X):
        return np.concatenate([X[:, :, BLENDSHAPES], X[:, :, DERIVED]], axis=2).astype(np.float32)

    return sel(d["Xtr"]), d["ytr"], sel(d["Xva"]), d["yva"], sel(d["Xte"]), d["yte"]


class BiLSTMClassifier(nn.Module):
    def __init__(self, in_dim=FEAT_DIM, hidden=64, K=K, dropout=0.3):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden * 2, K)

    def forward(self, x):
        x = self.norm(x)
        out, _ = self.lstm(x)
        pooled = out.mean(dim=1)
        return self.head(self.drop(pooled))


class TemporalTransformerClassifier(nn.Module):
    def __init__(self, in_dim=FEAT_DIM, d_model=64, n_heads=4, n_layers=2, T=16, K=K, dropout=0.3):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, d_model)
        self.pos = nn.Parameter(torch.randn(1, T, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, K)

    def forward(self, x):
        x = self.norm(x)
        h = self.proj(x) + self.pos
        h = self.encoder(h)
        pooled = h.mean(dim=1)
        return self.head(self.drop(pooled))


def cosine_warmup_lr(step, total_steps, warmup_steps, base_lr):
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return base_lr * 0.5 * (1 + math.cos(math.pi * prog))


def evaluate(model, X, y, K=K):
    model.eval()
    with torch.no_grad():
        logits = model(X)
        probs = F.softmax(logits, dim=1).numpy()
    preds = probs.argmax(axis=1)
    yl = y.numpy()
    return {
        "accuracy": float(accuracy_score(yl, preds)),
        "macro_f1": float(f1_score(yl, preds, average="macro", zero_division=0)),
        "ece": ece(probs, yl),
        "brier": brier(probs, yl, K),
    }


def train_model(model_cls, name, Xtr, ytr, Xva, yva, Xte, yte, cfg,
                 epochs=200, base_lr=3e-3, warmup_frac=0.1, label_smoothing=0.1, seed=42):
    torch.manual_seed(seed)
    model = model_cls()
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-2)
    total_steps = epochs
    warmup_steps = max(1, int(epochs * warmup_frac))

    best_f1, best_state, best_epoch = -1.0, None, -1
    t0 = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        lr = cosine_warmup_lr(epoch, total_steps, warmup_steps, base_lr)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad()
        logits = model(Xtr)
        loss = F.cross_entropy(logits, ytr, label_smoothing=label_smoothing)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if epoch % 5 == 0 or epoch == epochs - 1:
            m = evaluate(model, Xva, yva)
            if m["macro_f1"] > best_f1:
                best_f1, best_epoch = m["macro_f1"], epoch
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    fit_s = time.perf_counter() - t0

    val_metrics = evaluate(model, Xva, yva)
    test_metrics = evaluate(model, Xte, yte)
    result = {
        "model": name, "best_epoch": best_epoch, "fit_seconds": round(fit_s, 1),
        "val_accuracy": val_metrics["accuracy"], "val_macro_f1": val_metrics["macro_f1"],
        "test_accuracy": test_metrics["accuracy"], "test_macro_f1": test_metrics["macro_f1"],
        "test_ece": test_metrics["ece"], "test_brier": test_metrics["brier"],
    }
    print(f"[{name}] best_epoch={best_epoch} val_f1={val_metrics['macro_f1']:.3f} | "
          f"TEST acc={test_metrics['accuracy']:.3f} f1={test_metrics['macro_f1']:.3f} "
          f"({fit_s:.1f}s)")
    return result


def main():
    cfg = load_config()
    Xtr_np, ytr_np, Xva_np, yva_np, Xte_np, yte_np = load_seq_splits()
    print(f"Train N={len(Xtr_np)} Val N={len(Xva_np)} Test N={len(Xte_np)} feat_dim={FEAT_DIM}")

    rng = np.random.default_rng(cfg["seed"])
    Xtr_aug, ytr_aug = oversample_rare_classes(Xtr_np, ytr_np, rng, {2: 1023, 3: 1023})
    print("train counts (augmented):", {int(k): int(v) for k, v in zip(*np.unique(ytr_aug, return_counts=True))})

    Xtr = torch.from_numpy(Xtr_aug)
    ytr = torch.from_numpy(ytr_aug)
    Xva = torch.from_numpy(Xva_np)
    yva = torch.from_numpy(yva_np)
    Xte = torch.from_numpy(Xte_np)
    yte = torch.from_numpy(yte_np)

    results = []
    results.append(train_model(BiLSTMClassifier, "BiLSTM", Xtr, ytr, Xva, yva, Xte, yte, cfg))
    results.append(train_model(TemporalTransformerClassifier, "TemporalTransformer",
                                Xtr, ytr, Xva, yva, Xte, yte, cfg))

    baseline_pooled_macro_f1 = 0.260  # neural EAGER (fixed, mean-pooled), from run_real_honest.py
    baseline_classical_macro_f1 = 0.307  # LightGBM[blendshapes+derived], from staged_validation_extended
    best_temporal = max(results, key=lambda r: r["test_macro_f1"])

    out = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results": results,
        "comparison": {
            "pooled_neural_test_macro_f1": baseline_pooled_macro_f1,
            "best_classical_test_macro_f1": baseline_classical_macro_f1,
            "best_temporal_model": best_temporal["model"],
            "best_temporal_test_macro_f1": best_temporal["test_macro_f1"],
            "improvement_over_pooled_neural": best_temporal["test_macro_f1"] - baseline_pooled_macro_f1,
            "improvement_over_best_classical": best_temporal["test_macro_f1"] - baseline_classical_macro_f1,
        },
    }
    print("\n=== comparison ===")
    print(json.dumps(out["comparison"], indent=2))

    with open("results/eager/temporal_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nwrote results/eager/temporal_results.json")


if __name__ == "__main__":
    main()
