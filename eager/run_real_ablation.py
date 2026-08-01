"""Face-only ablation on real DAiSEE data.

The default --real run trains on 7 modalities, 3 of which (typing/mouse/scroll) are
synthetic AND generated as a direct function of the ground-truth label
(eager/streams.py make_sample -> gen_behavior(state, ...)). That leaks the label and
inflates accuracy regardless of whether the real face data is informative.

This script:
  1. Ingests real DAiSEE Train/Validation face windows via MediaPipe (or loads a cache).
  2. Trains/evaluates the ORIGINAL 7-modality setup (reproduces the leaky number).
  3. Trains/evaluates a face-only-effective variant: same 7-modality architecture, but
     typing/mouse/scroll are replaced with label-INDEPENDENT gaussian noise, so the
     model can only learn from face/gaze/blink/headpose (all real, DAiSEE-derived).
  4. Prints both results side by side.
"""
import json
import os
import time
import numpy as np
import torch

from model.config import load_config
from eager.daisee_ingest import build_split
from eager.train_eager import build_batch, train_eager
from eager.eval_eager import evaluate
from eager.edl import to_alpha
from eager.calibrate import ece, apply_temperature, fit_temperature

CACHE = "results/eager/real_face_cache.npz"


def get_real_face_data(cfg):
    ec = cfg["eager"]
    T = ec["window"]
    if os.path.exists(CACHE):
        print(f"loading cached real face windows from {CACHE}")
        d = np.load(CACHE)
        return d["Xtr"], d["ytr"], d["Xva"], d["yva"]
    daisee_dir = ec["paths"]["daisee_dir"]
    t0 = time.time()
    Xtr, ytr, rep_tr = build_split(daisee_dir, "Train", T=T)
    Xva, yva, rep_va = build_split(daisee_dir, "Validation", T=T)
    print("ingest report:", rep_tr, rep_va, "elapsed", time.time() - t0)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez_compressed(CACHE, Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva)
    return Xtr, ytr, Xva, yva


def make_windows_noise_behavior(X_face, y, T, seed, leak_behavior):
    """Like build_batch, but optionally replaces typing/mouse/scroll with
    label-independent gaussian noise instead of label-conditioned synthetic streams."""
    from eager.streams import make_sample
    from eager.synth import gen_behavior
    rng = np.random.default_rng(seed)
    states = ["engaged", "bored", "confused", "frustrated"]
    per_mod = None
    for i in range(len(X_face)):
        if leak_behavior:
            s = make_sample(X_face[i], states[int(y[i])], T, rng)
        else:
            # face-derived modalities: real. behavior: label-independent noise,
            # same shape/scale as gen_behavior's output but no state dependency.
            face = X_face[i].astype(np.float32)
            s = {
                "face": face,
                "gaze": face[:, [11, 12]],
                "blink": face[:, [9]],
                "headpose": face[:, [0, 1, 2]],
            }
            dummy_state = states[rng.integers(0, 4)]  # decoupled from true y[i]
            behav = gen_behavior(dummy_state, T, rng)
            s.update(behav)
        if per_mod is None:
            per_mod = {m: [] for m in s}
        for m in per_mod:
            per_mod[m].append(s[m])
    windows = {m: torch.from_numpy(np.stack(v).astype(np.float32)) for m, v in per_mod.items()}
    return windows, torch.from_numpy(np.asarray(y, dtype=np.int64))


def run_variant(name, Xtr, ytr, Xva, yva, cfg, leak_behavior):
    ec = cfg["eager"]
    T = ec["window"]
    K = len(ec["states"])
    tr_w, tr_y = make_windows_noise_behavior(Xtr, ytr, T, cfg["seed"], leak_behavior)
    va_w, va_y = make_windows_noise_behavior(Xva, yva, T, cfg["seed"] + 1, leak_behavior)
    model = train_eager(tr_w, tr_y, cfg, epochs=30)
    metrics = evaluate(model, va_w, va_y, K=K)
    model.eval()
    with torch.no_grad():
        out = model(va_w)
    probs = out["prob"].numpy()
    logits = np.log(to_alpha(out["fused_evidence"]).numpy())
    labels = va_y.numpy()
    Temp = fit_temperature(logits, labels)
    cal_probs = apply_temperature(logits, Temp)
    result = {
        "variant": name,
        "leak_behavior": leak_behavior,
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "ece_before": ece(probs, labels),
        "ece_after": ece(cal_probs, labels),
        "brier": metrics["brier"],
    }
    print(f"[{name}] acc={result['accuracy']:.3f} f1={result['macro_f1']:.3f} "
          f"ece={result['ece_before']:.3f}->{result['ece_after']:.3f} brier={result['brier']:.3f}")
    return result


def main():
    cfg = load_config()
    Xtr, ytr, Xva, yva = get_real_face_data(cfg)
    print(f"Train N={len(Xtr)}  Val N={len(Xva)}")

    leaky = run_variant("leaky-7modality (reproduces --real default)", Xtr, ytr, Xva, yva, cfg, leak_behavior=True)
    honest = run_variant("face-only-effective (behavior=label-independent noise)", Xtr, ytr, Xva, yva, cfg, leak_behavior=False)

    out = {"leaky": leaky, "face_only_effective": honest}
    with open("results/eager/real_ablation.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
