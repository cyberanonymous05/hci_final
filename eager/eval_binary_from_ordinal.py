"""Binary high/low metrics for the deep arm, read off the ordinal head.

The interface does not consume four-level predictions -- it consumes one
probability per dimension, `p_high`, and compares it to a threshold. Every deep
result so far is reported as four-level accuracy and QWK, which says nothing
directly about whether the model can drive a UI. The blendshape models *are*
reported that way (`per_class_analysis.json`), and two of them are at chance:
Confusion ROC-AUC 0.510, Frustration 0.528.

So the question this answers is narrow and practical: **would deploying the
multi-task deep model make the Confusion and Frustration adaptations real, or
merely more frequent?**

No refitting is involved. The Frank-Hall head already predicts P(level > k) for
k in {0,1,2}; with the project's `high = level >= 2` convention, P(level > 1) is
exactly the quantity wanted, so this is a readout rather than a new model. The
cumulative probabilities are made monotone first (the same cummin the level
decode applies) because independently-produced logits do not guarantee it.

    python -m eager.eval_binary_from_ordinal \\
        --checkpoint results/eager/gpu_checkpoints/gpu_train_multitask_final_all_seed0.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef,
    roc_auc_score,
)

from eager.gpu_train import (
    DIMENSIONS, CachedClips, ThreadedClipLoader, as_per_dimension, build_model,
    to_device_normalised,
)

HIGH_THRESHOLD = 2   # matches per_class_analysis.json


@torch.no_grad()
def collect(model, loader, device, n_dims, amp=True):
    """p_high per dimension and the true binary labels."""
    model.eval()
    ps, ys = [], []
    for xb, yb in loader:
        xb = to_device_normalised(xb, device)
        with torch.autocast(device_type=device.split(":")[0], enabled=amp):
            out = as_per_dimension(model(xb), n_dims)
        # cumulative probabilities, forced non-increasing in k
        p = torch.sigmoid(out).float().cpu().numpy()
        p = np.minimum.accumulate(p, axis=-1)
        # index 1 == P(level > 1) == P(level >= 2) == P(high)
        ps.append(p[..., 1] if n_dims > 1 else p[:, 1])
        ys.append(yb.numpy())
    return np.concatenate(ps), np.concatenate(ys)


def metrics_for(p_high: np.ndarray, y_level: np.ndarray) -> dict:
    y = (y_level >= HIGH_THRESHOLD).astype(int)
    pred = (p_high >= 0.5).astype(int)
    maj = int(np.bincount(y, minlength=2).argmax())
    out = {
        "n": int(len(y)),
        "positive_rate": float(y.mean()),
        "accuracy": float(accuracy_score(y, pred)),
        "majority_baseline_accuracy": float(accuracy_score(y, np.full_like(y, maj))),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)) if len(set(pred)) > 1 else 0.0,
        "recall_high": float((pred[y == 1] == 1).mean()) if (y == 1).any() else 0.0,
        "predicted_high_rate": float(pred.mean()),
    }
    # ROC-AUC needs both classes present; a degenerate split is a real outcome
    # here rather than an error, so report it as null instead of raising.
    out["roc_auc"] = float(roc_auc_score(y, p_high)) if len(set(y)) > 1 else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--daisee-dir", default="data/raw/daisee")
    ap.add_argument("--cache-dir", default="results/eager/frame_cache")
    ap.add_argument("--split", default="Test")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--out", default="results/eager/deep_binary_metrics.json")
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    multitask = bool(cfg.get("multitask"))
    n_dims = len(DIMENSIONS) if multitask else 1
    dims = list(DIMENSIONS) if multitask else [cfg["dimension"]]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_out = ((4 - 1) if cfg.get("ordinal", True) else 4) * n_dims
    model = build_model(n_out, cfg.get("encoder_weights"), device,
                        cfg.get("encoder_arch", "resnet18"))
    model.load_state_dict(ck["model"])

    ds = CachedClips(Path(args.daisee_dir), Path(args.cache_dir), args.split,
                     "all" if multitask else cfg["dimension"], cfg["frames"],
                     cfg["image_size"], train=False,
                     face_crop=bool(cfg.get("face_crop")))
    dl = ThreadedClipLoader(ds, args.batch_size, shuffle=False, drop_last=False,
                            threads=args.workers, cached=True)

    p, y = collect(model, dl, device, n_dims, amp=bool(cfg.get("amp", True)))
    if n_dims == 1:
        p, y = p[:, None], y[:, None]

    res = {
        "checkpoint": args.checkpoint,
        "split": args.split,
        "high_threshold": HIGH_THRESHOLD,
        "note": ("p_high read from the ordinal head as P(level > 1); no refitting "
                 "or threshold search. Compare against per_class_analysis.json, "
                 "which reports the same quantities for the deployed blendshape "
                 "models."),
        "epoch_selected": ck.get("epoch"),
        "dimensions": {d: metrics_for(p[:, i], y[:, i]) for i, d in enumerate(dims)},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))

    print(f"{'dimension':12s} {'ROC-AUC':>8s} {'MCC':>7s} {'bal-acc':>8s} "
          f"{'recall_high':>12s} {'pred_high_rate':>15s}")
    for d, m in res["dimensions"].items():
        auc = "  null" if m["roc_auc"] is None else f"{m['roc_auc']:8.3f}"
        print(f"{d:12s} {auc} {m['mcc']:+7.3f} {m['balanced_accuracy']:8.3f} "
              f"{m['recall_high']:12.3f} {m['predicted_high_rate']:15.3f}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()


def select_thresholds(p_val: np.ndarray, y_val: np.ndarray, dims: list[str]) -> dict:
    """Per-dimension threshold chosen on Validation by macro-F1.

    A fixed 0.5 is only correct when the head is calibrated for a balanced
    prior, and it is not: on Frustration the deep model ranks well (ROC-AUC
    0.741) while never crossing 0.5, so at 0.5 it fires on 0% of frames and
    looks useless. Selecting the operating point is the standard fix and is what
    the blendshape pipeline already does -- on Validation, never on Test.
    """
    out = {}
    for i, d in enumerate(dims):
        y = (y_val[:, i] >= HIGH_THRESHOLD).astype(int)
        best_t, best_f1 = 0.5, -1.0
        for t in np.linspace(0.02, 0.98, 97):
            f1 = f1_score(y, (p_val[:, i] >= t).astype(int),
                          average="macro", zero_division=0)
            if f1 > best_f1:
                best_t, best_f1 = float(t), float(f1)
        out[d] = {"threshold": best_t, "validation_macro_f1": best_f1}
    return out
