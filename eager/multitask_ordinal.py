"""Shared multi-task architecture with ordinal prediction heads, per the reviewer's
direction: one shared encoder trunk, four per-dimension ordinal heads
(Engagement/Boredom/Confusion/Frustration), each respecting DAiSEE's native 4-level
ordinal structure (0=very low .. 3=very high) instead of collapsing to binary
high/low (eager/train_per_dimension_models.py) or an unordered dominant-state label
(eager/daisee.py).

Ordinal heads use the CORAL framework (Cao, Mirjalili & Raschka, 2020 --
"Rank Consistent Ordinal Regression for Neural Networks with Application to Age
Estimation"): a K-level ordinal target becomes K-1 binary "is level > threshold t"
classifiers that share the same weight vector and differ only in a per-threshold
bias, which guarantees rank-monotonic predictions by construction (unlike training
K-1 independent binary classifiers, which can produce non-monotonic, incoherent
predictions -- e.g. "level > 1" predicted true but "level > 0" predicted false).

Motivation for sharing one trunk across all four dimensions: the four DAiSEE affect
dimensions are correlated (they come from the same underlying video), and real
labelled data is scarce, especially at the rare intensity levels -- multi-task
learning is specifically suited to this regime, letting each dimension's gradient
signal regularise the shared representation the others draw on.
"""
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score

from eager.per_dimension_eval import BLENDSHAPES, DERIVED, CACHE, DIMENSIONS, load_features_and_dims

FEAT_DIM = 57
N_LEVELS = 4  # 0..3


class CoralHead(nn.Module):
    """K-1 rank-consistent binary thresholds sharing one linear projection."""

    def __init__(self, in_dim, n_levels=N_LEVELS):
        super().__init__()
        self.n_thresholds = n_levels - 1
        self.shared = nn.Linear(in_dim, 1, bias=False)
        self.bias = nn.Parameter(torch.zeros(self.n_thresholds))

    def forward(self, h):
        logits = self.shared(h) + self.bias  # [B, n_thresholds]
        return logits

    @staticmethod
    def logits_to_level(logits):
        probs = torch.sigmoid(logits)
        return (probs > 0.5).sum(dim=1)  # rank-consistent by construction

    @staticmethod
    def logits_to_level_probs(logits):
        """P(level >= t) for t=1..K-1, as calibrated-ish probabilities."""
        return torch.sigmoid(logits)


def coral_loss(logits, levels, n_thresholds):
    # target[i, t] = 1 if levels[i] > t, for t = 0..n_thresholds-1
    device = logits.device
    thresholds = torch.arange(n_thresholds, device=device).unsqueeze(0)  # [1, T]
    targets = (levels.unsqueeze(1) > thresholds).float()  # [B, T]
    return F.binary_cross_entropy_with_logits(logits, targets)


class SharedMultiTaskOrdinal(nn.Module):
    def __init__(self, in_dim=FEAT_DIM, d_model=64, dropout=0.3):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, d_model), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d_model, d_model), nn.ReLU(),
        )
        self.heads = nn.ModuleDict({dim: CoralHead(d_model) for dim in DIMENSIONS})

    def forward(self, x):
        h = self.trunk(self.norm(x))
        return {dim: self.heads[dim](h) for dim in DIMENSIONS}, h


def load_pool_and_test():
    data = load_features_and_dims()
    X_tr, X_va, X_te = data["Train"]["X"], data["Validation"]["X"], data["Test"]["X"]
    y_tr = {d: data["Train"]["labels"][d].values.astype(np.int64) for d in DIMENSIONS}
    y_va = {d: data["Validation"]["labels"][d].values.astype(np.int64) for d in DIMENSIONS}
    y_te = {d: data["Test"]["labels"][d].values.astype(np.int64) for d in DIMENSIONS}

    X_pool = np.concatenate([X_tr, X_va], axis=0)
    y_pool = {d: np.concatenate([y_tr[d], y_va[d]], axis=0) for d in DIMENSIONS}
    return X_pool, y_pool, X_te, y_te


def evaluate(model, X, y_dict):
    model.eval()
    with torch.no_grad():
        logits_dict, _ = model(X)
    out = {}
    for dim in DIMENSIONS:
        levels_pred = CoralHead.logits_to_level(logits_dict[dim]).numpy()
        y_true = y_dict[dim].numpy() if torch.is_tensor(y_dict[dim]) else y_dict[dim]
        out[dim] = {
            "accuracy": float(accuracy_score(y_true, levels_pred)),
            "macro_f1": float(f1_score(y_true, levels_pred, average="macro", zero_division=0)),
            "qwk": float(cohen_kappa_score(y_true, levels_pred, weights="quadratic")),
            "binary_accuracy": float(accuracy_score(y_true >= 2, levels_pred >= 2)),
            "binary_macro_f1": float(f1_score(y_true >= 2, levels_pred >= 2, average="macro", zero_division=0)),
        }
    return out


def train(epochs=300, lr=3e-3, seed=42):
    X_pool, y_pool, X_te, y_te = load_pool_and_test()
    torch.manual_seed(seed)

    X_pool_t = torch.from_numpy(X_pool.astype(np.float32))
    y_pool_t = {d: torch.from_numpy(y_pool[d]) for d in DIMENSIONS}
    X_te_t = torch.from_numpy(X_te.astype(np.float32))
    y_te_t = {d: torch.from_numpy(y_te[d]) for d in DIMENSIONS}

    # Hold out a small slice of the pool for early-stopping model selection --
    # Validation was folded into the training pool for more real rare-level data
    # (per the earlier session's finding that this genuinely helps), so a fresh
    # small stratified slice (on Engagement, the most skewed dimension) takes its
    # place for checkpoint selection.
    rng = np.random.default_rng(seed)
    n = len(X_pool)
    idx = rng.permutation(n)
    n_dev = max(200, int(0.1 * n))
    dev_idx, tr_idx = idx[:n_dev], idx[n_dev:]

    model = SharedMultiTaskOrdinal()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    best_score, best_state, best_epoch = -1.0, None, -1
    t0 = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        logits_dict, _ = model(X_pool_t[tr_idx])
        loss = sum(coral_loss(logits_dict[d], y_pool_t[d][tr_idx], N_LEVELS - 1) for d in DIMENSIONS)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if epoch % 5 == 0 or epoch == epochs - 1:
            dev_metrics = evaluate(model, X_pool_t[dev_idx], {d: y_pool_t[d][dev_idx] for d in DIMENSIONS})
            mean_qwk = np.mean([dev_metrics[d]["qwk"] for d in DIMENSIONS])
            if mean_qwk > best_score:
                best_score, best_epoch = mean_qwk, epoch
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    fit_s = time.perf_counter() - t0
    print(f"early-stopped at epoch {best_epoch} (dev mean QWK={best_score:.3f}), fit {fit_s:.1f}s")

    test_metrics = evaluate(model, X_te_t, y_te_t)
    return model, test_metrics


def main():
    model, test_metrics = train()
    print("\n=== per-dimension Test metrics (shared multi-task ordinal model) ===")
    for dim in DIMENSIONS:
        m = test_metrics[dim]
        print(f"  {dim}: acc={m['accuracy']:.3f} macro_f1={m['macro_f1']:.3f} qwk={m['qwk']:.3f} "
              f"| binary_acc={m['binary_accuracy']:.3f} binary_macro_f1={m['binary_macro_f1']:.3f}")

    torch.save(model.state_dict(), "results/eager/multitask_ordinal_model.pt")
    with open("results/eager/multitask_ordinal_results.json", "w") as f:
        json.dump({"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "test_metrics": test_metrics}, f, indent=2)
    print("\nwrote results/eager/multitask_ordinal_model.pt + _results.json")


if __name__ == "__main__":
    main()
