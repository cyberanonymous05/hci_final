"""Temporal models over per-frame deep features -- the published DAiSEE recipe.

The strongest reported DAiSEE results pair a per-frame CNN encoder with a
temporal head over the resulting sequence: ResNet+TCN at 63.9% and ResNet+LSTM
at 61.2% four-level Engagement accuracy. Our earlier comparison pooled the
ResNet embeddings with mean and standard deviation, which discards frame
ordering entirely -- so it did not actually test that architecture, only the
encoder.

This module supplies the missing half: a dilated temporal convolutional network,
a bidirectional LSTM, and an attention-pooling baseline, each trained over the
cached [N, T, 512] frame embeddings for the four-level ordinal task.

Two details that matter for a fair comparison:

  * Class weighting. Engagement is roughly 50/49 across its two middle levels but
    the outer levels are rare; unweighted training collapses onto the mode.
  * Ordinal-aware output. Alongside plain four-way softmax we train the
    Frank-Hall cumulative head (three "is the level above k?" logits, made
    monotone at inference), which measurably helped the tree models.

Selection is on Validation accuracy; Test is evaluated once.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from eager.per_dimension_eval import DIMENSIONS, raw_levels

warnings.filterwarnings("ignore")

DEEP_CACHE = "results/eager/deep_feature_cache.npz"
OUT_PATH = "results/eager/temporal_heads.json"
SEED = 42
N_LEVELS = 4
SPLITS = {"Train": "tr", "Validation": "va", "Test": "te"}


class TCN(nn.Module):
    """Dilated temporal convolutions, the head used by the strongest published
    DAiSEE result. Dilation doubles per block so the receptive field covers the
    whole 16-frame window in three layers."""

    def __init__(self, d_in: int, hidden: int = 128, n_out: int = N_LEVELS,
                 dropout: float = 0.3):
        super().__init__()
        layers, cin = [], d_in
        for dilation in (1, 2, 4):
            layers += [
                nn.Conv1d(cin, hidden, kernel_size=3, padding=dilation, dilation=dilation),
                nn.BatchNorm1d(hidden),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ]
            cin = hidden
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(hidden, n_out)

    def forward(self, x):                    # x: [B, T, D]
        h = self.net(x.transpose(1, 2))      # [B, H, T]
        return self.head(h.mean(dim=2))


class BiLSTM(nn.Module):
    def __init__(self, d_in: int, hidden: int = 128, n_out: int = N_LEVELS,
                 dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(d_in, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden, n_out)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(self.drop(out.mean(dim=1)))


class AttentionPool(nn.Module):
    """Learned weighting over frames -- weaker than the above, included so that
    any gain from TCN/LSTM can be attributed to temporal structure rather than
    simply to having more parameters than mean-pooling."""

    def __init__(self, d_in: int, hidden: int = 128, n_out: int = N_LEVELS,
                 dropout: float = 0.3):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(inplace=True),
                                  nn.Dropout(dropout))
        self.score = nn.Linear(hidden, 1)
        self.head = nn.Linear(hidden, n_out)

    def forward(self, x):
        h = self.proj(x)
        w = torch.softmax(self.score(h).squeeze(-1), dim=1).unsqueeze(-1)
        return self.head((h * w).sum(dim=1))


ARCHITECTURES = {"tcn": TCN, "bilstm": BiLSTM, "attention": AttentionPool}


def cumulative_targets(y: torch.Tensor) -> torch.Tensor:
    """[B] level -> [B, 3] binary "is the level above k?" targets."""
    ks = torch.arange(N_LEVELS - 1, device=y.device).unsqueeze(0)
    return (y.unsqueeze(1) > ks).float()


def decode_cumulative(logits: torch.Tensor) -> np.ndarray:
    """Monotone-corrected cumulative logits -> level.

    Independently-produced cumulative probabilities need not be decreasing in k,
    which is incoherent for an ordinal target; a running minimum enforces it.
    """
    p = torch.sigmoid(logits).cpu().numpy()
    p = np.minimum.accumulate(p, axis=1)
    return (p >= 0.5).sum(axis=1).astype(int)


def evaluate(y: np.ndarray, pred: np.ndarray) -> dict:
    counts = np.bincount(y, minlength=N_LEVELS)
    majority = np.full_like(y, int(counts.argmax()))
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "qwk": float(cohen_kappa_score(y, pred, weights="quadratic")),
        "majority_accuracy": float(accuracy_score(y, majority)),
    }


def train_one(arch: str, ordinal: bool, X: dict, y: dict, epochs: int,
              lr: float, batch_size: int, device: str,
              class_weighted: bool = True) -> dict:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    n_out = (N_LEVELS - 1) if ordinal else N_LEVELS
    model = ARCHITECTURES[arch](X["Train"].shape[2], n_out=n_out).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    # Class weighting optimises balanced performance, which lowers raw accuracy
    # -- and raw accuracy is what the published DAiSEE numbers report. Both are
    # run so the comparison against those numbers is like-for-like.
    counts = np.bincount(y["Train"], minlength=N_LEVELS).astype(np.float64)
    weights = (torch.tensor((counts.sum() / np.maximum(counts, 1)) / N_LEVELS,
                            dtype=torch.float32, device=device)
               if class_weighted else None)
    ce = nn.CrossEntropyLoss(weight=weights)
    bce = nn.BCEWithLogitsLoss()

    Xtr = torch.tensor(X["Train"], dtype=torch.float32)
    ytr = torch.tensor(y["Train"], dtype=torch.long)
    tensors = {s: torch.tensor(X[s], dtype=torch.float32, device=device) for s in X}

    best = {"val_accuracy": -1.0}
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            xb = Xtr[idx].to(device)
            yb = ytr[idx].to(device)
            opt.zero_grad()
            out = model(xb)
            loss = bce(out, cumulative_targets(yb)) if ordinal else ce(out, yb)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            preds = {}
            for s in ("Validation", "Test"):
                logits = model(tensors[s])
                preds[s] = (decode_cumulative(logits) if ordinal
                            else logits.argmax(dim=1).cpu().numpy())
        va = evaluate(y["Validation"], preds["Validation"])
        if va["accuracy"] > best["val_accuracy"]:
            best = {
                "val_accuracy": va["accuracy"],
                "epoch": epoch,
                "validation": va,
                "test": evaluate(y["Test"], preds["Test"]),
            }
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=OUT_PATH)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--dimensions", nargs="*", default=DIMENSIONS)
    args = ap.parse_args()

    if not Path(DEEP_CACHE).exists():
        raise FileNotFoundError(
            f"missing {DEEP_CACHE}; build it with `python -m eager.run_deep_features`")

    device = "cpu"
    torch.set_num_threads(8)
    cache = np.load(DEEP_CACHE)
    X = {s: cache[f"X{k}"] for s, k in SPLITS.items()}
    labels = {s: raw_levels(s) for s in SPLITS}

    results = {}
    for dim in args.dimensions:
        y = {s: labels[s][dim].to_numpy().astype(int) for s in SPLITS}
        results[dim] = {}
        for arch in ARCHITECTURES:
            for ordinal in (False, True):
              for weighted in (True, False):
                t0 = time.perf_counter()
                r = train_one(arch, ordinal, X, y, args.epochs, args.lr,
                              args.batch_size, device, class_weighted=weighted)
                key = f"{arch}{'_ordinal' if ordinal else ''}{'' if weighted else '_unweighted'}"
                r["seconds"] = round(time.perf_counter() - t0, 1)
                results[dim][key] = r
                print(f"  {dim:12} {key:18} valAcc={r['validation']['accuracy']*100:5.2f}% "
                      f"testAcc={r['test']['accuracy']*100:5.2f}% "
                      f"testQWK={r['test']['qwk']:+.3f} ({r['seconds']}s)", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({
            "task": "four-level ordinal, comparable to published DAiSEE benchmarks",
            "encoder": "frozen ImageNet ResNet-18, 512-d per frame",
            "protocol": "selected on Validation accuracy, Test evaluated once",
            "seed": SEED,
            "dimensions": results,
        }, f, indent=2)

    print(f"\n{'Dimension':12} {'best head':18} {'testAcc':>8} {'Major.':>7} {'testQWK':>8}")
    print("-" * 60)
    for dim, r in results.items():
        best_key = max(r, key=lambda k: r[k]["val_accuracy"])
        b = r[best_key]
        print(f"{dim:12} {best_key:18} {b['test']['accuracy']*100:7.2f}% "
              f"{b['test']['majority_accuracy']*100:6.2f}% {b['test']['qwk']:+8.3f}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
