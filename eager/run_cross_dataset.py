"""Cross-dataset validation: DAiSEE-trained engagement model, EngageNet test set.

Protocol, fixed in advance (docs/dataset_access_requests.md):
  * the model is loaded from results/eager/per_dimension_models/engagement.pkl
    exactly as shipped -- no fine-tuning, no re-fitting, no re-calibration;
  * the temperature stored alongside it is the one fitted on DAiSEE Validation,
    applied unchanged;
  * features are extracted with the identical pipeline used for DAiSEE;
  * EngageNet's four classes are collapsed to binary by a mapping declared
    before any result was seen.

A performance drop relative to DAiSEE is the expected outcome. It is reported
as-is. Nothing in this script may be tuned in response to its own output.

Usage:
    python -m eager.run_cross_dataset \
        --engagenet-dir data/raw/engagenet \
        --labels data/raw/engagenet/labels/test.csv \
        --video-root data/raw/engagenet/videos/Test
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import lightgbm  # noqa: F401  -- OpenMP registration guard, see conftest.py
import numpy as np
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, brier_score_loss, classification_report,
    confusion_matrix, f1_score, matthews_corrcoef, roc_auc_score,
)

from eager.calibrate import apply_temperature, ece
from eager.engagenet_ingest import build_split

BLENDSHAPES = slice(0, 52)
DERIVED = slice(1486, 1491)
MODEL_PATH = "results/eager/per_dimension_models/engagement.pkl"
OUT_PATH = "results/eager/cross_dataset_engagenet.json"
FEATURE_CACHE = "results/eager/engagenet_feature_cache.npz"


def to_model_features(X: np.ndarray) -> np.ndarray:
    """[N, T, 1491] -> [N, 57], matching eager/per_dimension_eval.load_features_and_dims."""
    return np.concatenate(
        [X[:, :, BLENDSHAPES], X[:, :, DERIVED]], axis=2
    ).mean(axis=1)


def evaluate(model, temperature: float, X: np.ndarray, y: np.ndarray) -> dict:
    probs_raw = model.predict_proba(X)
    logits = np.log(probs_raw + 1e-12)
    probs_cal = apply_temperature(logits, temperature)
    preds = probs_cal.argmax(axis=1)
    p_high = probs_cal[:, 1]

    report = classification_report(
        y, preds, labels=[0, 1], target_names=["low", "high"],
        output_dict=True, zero_division=0,
    )
    out = {
        "n": int(len(y)),
        "positive_rate": float(y.mean()),
        "accuracy": float(accuracy_score(y, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y, preds)),
        "macro_f1": float(f1_score(y, preds, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y, preds)) if len(set(y)) > 1 else None,
        "ece_before": ece(probs_raw, y),
        "ece_after": ece(probs_cal, y),
        "brier": float(brier_score_loss(y, p_high)) if len(set(y)) > 1 else None,
        "temperature_from_daisee": float(temperature),
        "per_class": report,
        "confusion_matrix": confusion_matrix(y, preds, labels=[0, 1]).tolist(),
    }
    if len(set(y)) > 1:
        out["roc_auc"] = float(roc_auc_score(y, p_high))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engagenet-dir", required=True)
    ap.add_argument("--labels", required=True, help="EngageNet test-split label CSV")
    ap.add_argument("--video-root", default=None)
    ap.add_argument("--model", default=MODEL_PATH)
    ap.add_argument("--out", default=OUT_PATH)
    ap.add_argument("--cache", default=FEATURE_CACHE)
    ap.add_argument("--frames-per-clip", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    cache = Path(args.cache)
    if cache.exists():
        print(f"reusing cached EngageNet features from {cache}")
        d = np.load(cache, allow_pickle=True)
        Xw, y = d["X"], d["y"]
        provenance = json.loads(str(d["provenance"]))
    else:
        Xw, y, provenance = build_split(
            args.engagenet_dir, args.labels, video_root=args.video_root,
            T=args.frames_per_clip, limit=args.limit, n_workers=args.workers,
        )
        np.savez_compressed(cache, X=Xw, y=y, provenance=json.dumps(provenance))
        print(f"cached EngageNet features to {cache}")
    print(json.dumps(provenance, indent=2))

    X = to_model_features(Xw)

    with open(args.model, "rb") as f:
        bundle = pickle.load(f)
    model, temperature = bundle["model"], bundle["temperature"]

    result = {
        "protocol": (
            "DAiSEE-trained engagement classifier applied to EngageNet with no "
            "fine-tuning and no re-calibration; temperature carried over from "
            "DAiSEE Validation."
        ),
        "model_path": args.model,
        "provenance": provenance,
        "engagenet_test": evaluate(model, temperature, X, y),
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    m = result["engagenet_test"]
    print(
        f"\nEngageNet test (n={m['n']}): acc={m['accuracy']:.3f} "
        f"macro-F1={m['macro_f1']:.3f} bal-acc={m['balanced_accuracy']:.3f} "
        f"ECE={m['ece_before']:.3f}->{m['ece_after']:.3f}"
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
