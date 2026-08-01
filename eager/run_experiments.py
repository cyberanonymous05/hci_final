import argparse
import json
import os
import numpy as np
import torch
from model.config import load_config
from eager.daisee import synth_face_dataset
from eager.train_eager import build_batch, train_eager
from eager.eval_eager import evaluate, robustness_shift
from eager.edl import to_alpha
from eager.calibrate import ece, apply_temperature, fit_temperature
from eager.gate import sweep_tau


def split_indices(n, val_frac, seed):
    """Deterministic shuffled train/val index split."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = int(round(n * val_frac))
    return perm[n_val:], perm[:n_val]


def load_data(cfg, real, limit):
    """Return (tr_w, tr_y, va_w, va_y, provenance).

    Synthetic (default): mean-shifted synthetic face, random 70/30 split.
    Real: DAiSEE face via MediaPipe on the OFFICIAL Train/Validation splits. Behavioural
    modalities (typing/mouse/scroll) are synthetic and label-conditioned in both cases —
    the declared data limitation, since no dataset aligns them with facial affect.
    """
    ec = cfg["eager"]
    T = ec["window"]
    if not real:
        X, y = synth_face_dataset(n_per_state=40, T=T, seed=cfg["seed"])
        tr, va = split_indices(len(X), val_frac=0.3, seed=cfg["seed"])
        tr_w, tr_y = build_batch(X[tr], y[tr], T=T, seed=cfg["seed"])
        va_w, va_y = build_batch(X[va], y[va], T=T, seed=cfg["seed"] + 1)
        return tr_w, tr_y, va_w, va_y, {"source": "synthetic", "n_per_state": 40}

    from eager.daisee_ingest import build_split
    daisee_dir = ec["paths"]["daisee_dir"]
    Xtr, ytr, rep_tr = build_split(daisee_dir, "Train", T=T, limit=limit)
    Xva, yva, rep_va = build_split(daisee_dir, "Validation", T=T, limit=limit)
    if len(Xtr) == 0 or len(Xva) == 0:
        raise SystemExit(
            f"No DAiSEE clips ingested (train={rep_tr}, val={rep_va}). "
            f"Check {daisee_dir} layout — see eager/daisee_ingest docstring."
        )
    tr_w, tr_y = build_batch(Xtr, ytr, T=T, seed=cfg["seed"])
    va_w, va_y = build_batch(Xva, yva, T=T, seed=cfg["seed"] + 1)
    return tr_w, tr_y, va_w, va_y, {"source": "daisee", "train": rep_tr, "val": rep_va}


def main():
    ap = argparse.ArgumentParser(description="EAGER experiments (synthetic or real DAiSEE).")
    ap.add_argument("--real", action="store_true", help="use real DAiSEE face data")
    ap.add_argument("--limit", type=int, default=None, help="cap clips per split (smoke run)")
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()

    cfg = load_config()
    ec = cfg["eager"]
    K = len(ec["states"])
    outdir = ec["paths"]["results_dir"]
    os.makedirs(outdir, exist_ok=True)

    tr_w, tr_y, va_w, va_y, provenance = load_data(cfg, args.real, args.limit)
    with open(os.path.join(outdir, "provenance.json"), "w") as f:
        json.dump(provenance, f, indent=2)

    # Train on the training split only; all metrics below are on held-out val.
    model = train_eager(tr_w, tr_y, cfg, epochs=args.epochs)

    metrics = evaluate(model, va_w, va_y, K=K)
    with open(os.path.join(outdir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # E6 mechanism check on val: forcing a modality to max uncertainty suppresses it.
    robustness = {m: robustness_shift(model, va_w, va_y, m) for m in ec["modalities"]}
    with open(os.path.join(outdir, "robustness.json"), "w") as f:
        json.dump(robustness, f, indent=2)

    # E2 calibration: temperature-scale log(alpha) logits fit on val, report ECE pre/post.
    model.eval()
    with torch.no_grad():
        out = model(va_w)
    probs = out["prob"].numpy()
    logits = np.log(to_alpha(out["fused_evidence"]).numpy())
    labels = va_y.numpy()
    T = fit_temperature(logits, labels)
    cal_probs = apply_temperature(logits, T)
    calibration = {
        "temperature": float(T),
        "ece_before": ece(probs, labels),
        "ece_after": ece(cal_probs, labels),
    }
    with open(os.path.join(outdir, "calibration.json"), "w") as f:
        json.dump(calibration, f, indent=2)

    # E4 gate on calibrated confidence, swept on val.
    cal_conf = cal_probs.max(axis=1)
    cal_correct = cal_probs.argmax(axis=1) == labels
    best_tau, table = sweep_tau(cal_conf, cal_correct, np.linspace(0.1, 0.9, 9),
                                lam_fp=1.0, lam_defer=0.2)
    with open(os.path.join(outdir, "gate_sweep.json"), "w") as f:
        json.dump({"best_tau": best_tau, "table": table}, f, indent=2)

    print(f"[{provenance['source']}] acc={metrics['accuracy']:.3f} "
          f"f1={metrics['macro_f1']:.3f} "
          f"ece={metrics['ece']:.3f}->{calibration['ece_after']:.3f} "
          f"brier={metrics['brier']:.3f} T={T:.2f} best_tau={best_tau:.2f}")


if __name__ == "__main__":
    main()
