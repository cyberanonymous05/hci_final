"""GPU training for the deep arm of the hybrid system.

The CPU experiments established that, within a CPU-feasible budget, a deep
pipeline does not beat the 57-dimensional blendshape encoder on DAiSEE
(Table: architectures). This module removes that budget constraint. It is the
*accuracy* arm of the hybrid design: the blendshape model remains the deployed,
explainable estimator, and this one exists to report a competitive number and to
bound how much interpretability actually costs.

Design notes, each responding to something measured rather than assumed:

  * Augmentation is on by default. The CPU fine-tuning run peaked at epoch 0 and
    declined every epoch after, i.e. it memorised 5,358 clips almost immediately.
    Scale alone makes that worse, so random crop, flip, colour jitter and
    temporal jitter are applied to every training clip.

  * Gradual unfreezing. Fine-tuning all 11.7M parameters from step 0 against a
    small dataset is the fastest route back to that overfitting. The encoder is
    frozen for --freeze-epochs, then unfrozen at a reduced learning rate.

  * Subject-aware validation is available (--subject-val). DAiSEE's official
    splits are subject-disjoint, but Validation and Test still disagreed by seven
    accuracy points in the CPU run; carving a subject-disjoint validation fold
    out of Train lets model selection happen without touching the official
    Validation set at all.

  * Ordinal head by default. The cumulative (Frank-Hall) decomposition beat plain
    multiclass on every dimension in the tree experiments.

  * Multi-seed. Single-run differences of one or two points on this data are
    within noise; --seeds 3 reports mean and standard deviation instead.

Usage:

    python -m eager.gpu_train --dimension Engagement --epochs 40 --seeds 3
    python -m eager.gpu_train --dimension Engagement --encoder-weights vggface2.pth
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from torch.utils.data import DataLoader, Dataset

from eager.daisee import parse_labels
from eager.daisee_ingest import _index_videos
from eager.deep_features import IMAGENET_MEAN, IMAGENET_STD, ResNet18, load_encoder

N_LEVELS = 4
OUT_PATH = "results/eager/gpu_train.json"
CKPT_DIR = Path("results/eager/gpu_checkpoints")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

class DaiseeClips(Dataset):
    """Decodes clips on demand so augmentation can act on raw frames.

    Caching pre-extracted features would be faster but would fix the crop and
    colour of every clip for the whole run, which is exactly what we need to vary.
    """

    def __init__(self, daisee_dir: Path, split: str, dimension: str, T: int,
                 size: int, train: bool, indices: np.ndarray | None = None):
        rows = parse_labels(daisee_dir / "Labels" / f"{split}Labels.csv")
        index = _index_videos(daisee_dir / "DataSet" / split)
        import pandas as pd
        df = pd.read_csv(daisee_dir / "Labels" / f"{split}Labels.csv")
        df.columns = [c.strip() for c in df.columns]

        self.items = []
        for (clip_id, _), level in zip(rows, df[dimension].to_numpy()):
            p = index.get(Path(clip_id).stem) or index.get(clip_id)
            if p is not None:
                self.items.append((str(p), int(level), str(clip_id)[:6]))
        if indices is not None:
            self.items = [self.items[i] for i in indices]

        self.T, self.size, self.train = T, size, train

    def __len__(self):
        return len(self.items)

    def subjects(self) -> np.ndarray:
        return np.array([s for _, _, s in self.items])

    def labels(self) -> np.ndarray:
        return np.array([y for _, y, _ in self.items])

    def _sample_indices(self, total: int) -> np.ndarray:
        idx = np.linspace(0, total - 1, num=self.T)
        if self.train:
            # Temporal jitter: nudge each sampled index within its own segment,
            # so two epochs never see exactly the same frames from a clip.
            span = max(1.0, (total - 1) / self.T)
            idx = idx + np.random.uniform(-span / 2, span / 2, self.T)
        return np.clip(idx, 0, total - 1).astype(int)

    def __getitem__(self, i):
        import cv2
        path, level, _ = self.items[i]
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        if total <= 0:
            cap.release()
            return torch.zeros(self.T, 3, self.size, self.size), level

        want = set(self._sample_indices(total).tolist())
        frames, j = [], 0
        ok, frame = cap.read()
        while ok:
            if j in want:
                frames.append(frame)
            j += 1
            ok, frame = cap.read()
        cap.release()
        if not frames:
            return torch.zeros(self.T, 3, self.size, self.size), level
        while len(frames) < self.T:
            frames.append(frames[-1])
        frames = frames[:self.T]

        # One crop/flip/jitter decision per clip, applied to all its frames, so
        # temporal structure is not destroyed by per-frame transforms.
        if self.train:
            scale = np.random.uniform(0.85, 1.0)
            fx = np.random.uniform(0, 1 - scale)
            fy = np.random.uniform(0, 1 - scale)
            flip = np.random.rand() < 0.5
            brightness = np.random.uniform(0.85, 1.15)
            contrast = np.random.uniform(0.85, 1.15)

        out = np.empty((self.T, self.size, self.size, 3), np.float32)
        for k, f in enumerate(frames):
            if self.train:
                h, w = f.shape[:2]
                ch, cw = int(h * scale), int(w * scale)
                y0, x0 = int(fy * h), int(fx * w)
                f = f[y0:y0 + ch, x0:x0 + cw]
                if flip:
                    f = f[:, ::-1]
            f = cv2.resize(f, (self.size, self.size))
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            if self.train:
                rgb = np.clip((rgb - 0.5) * contrast + 0.5 * brightness, 0, 1)
            out[k] = rgb

        out = (out - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(out.transpose(0, 3, 1, 2)), level


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class TemporalTCN(nn.Module):
    def __init__(self, d_in: int, hidden: int, n_out: int, dropout: float):
        super().__init__()
        layers, cin = [], d_in
        for dilation in (1, 2, 4):
            layers += [
                nn.Conv1d(cin, hidden, 3, padding=dilation, dilation=dilation),
                nn.BatchNorm1d(hidden), nn.GELU(), nn.Dropout(dropout),
            ]
            cin = hidden
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(hidden, n_out)

    def forward(self, x):                      # [B, T, D]
        h = self.net(x.transpose(1, 2))
        return self.head(h.mean(dim=2))


class ClipModel(nn.Module):
    def __init__(self, encoder: ResNet18, n_out: int, hidden: int = 256,
                 dropout: float = 0.4):
        super().__init__()
        self.encoder = encoder
        self.temporal = TemporalTCN(512, hidden, n_out, dropout)

    def set_encoder_trainable(self, flag: bool):
        for p in self.encoder.parameters():
            p.requires_grad_(flag)

    def forward(self, x):                      # [B, T, 3, H, W]
        B, T = x.shape[:2]
        f = self.encoder.embed(x.flatten(0, 1)).view(B, T, -1)
        return self.temporal(f)


def build_model(n_out: int, weights: str | None, device: str) -> ClipModel:
    encoder = load_encoder() if weights is None else _load_custom(weights)
    torch.set_grad_enabled(True)
    return ClipModel(encoder, n_out).to(device)


def _load_custom(path: str) -> ResNet18:
    """Load a non-ImageNet ResNet-18 checkpoint, e.g. a face-pretrained one.

    Face-pretrained weights (VGGFace2, MS-Celeb) are the single largest expected
    gain over ImageNet initialisation for this task, so unknown/extra keys are
    tolerated rather than fatal.
    """
    model = ResNet18()
    sd = torch.load(path, map_location="cpu")
    sd = sd.get("state_dict", sd)
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"loaded {path}: {len(missing)} missing, {len(unexpected)} unexpected keys")
    return model


# ---------------------------------------------------------------------------
# Train / evaluate
# ---------------------------------------------------------------------------

def cumulative_targets(y, device):
    ks = torch.arange(N_LEVELS - 1, device=device).unsqueeze(0)
    return (y.unsqueeze(1) > ks).float()


def decode(logits, ordinal: bool) -> np.ndarray:
    """Logits -> integer level. Detaches so this is safe to call outside no_grad."""
    logits = logits.detach()
    if not ordinal:
        return logits.argmax(dim=1).cpu().numpy()
    # Cumulative probabilities must be non-increasing in k for the level readout
    # to be coherent; independently-produced logits do not guarantee that.
    p = torch.sigmoid(logits).float().cpu().numpy()
    return (np.minimum.accumulate(p, axis=1) >= 0.5).sum(axis=1).astype(int)


def metrics(y, pred) -> dict:
    counts = np.bincount(y, minlength=N_LEVELS)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "qwk": float(cohen_kappa_score(y, pred, weights="quadratic")),
        "majority_accuracy": float(
            accuracy_score(y, np.full_like(y, int(counts.argmax())))),
    }


@torch.no_grad()
def evaluate(model, loader, ordinal, device, amp) -> dict:
    model.eval()
    preds, ys = [], []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        with torch.autocast(device_type=device.split(":")[0], enabled=amp):
            out = model(xb)
        preds.append(decode(out, ordinal))
        ys.append(yb.numpy())
    return metrics(np.concatenate(ys), np.concatenate(preds))


def run_seed(args, seed: int, device: str) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    daisee = Path(args.daisee_dir)
    train_full = DaiseeClips(daisee, "Train", args.dimension, args.frames,
                             args.image_size, train=True)

    if args.subject_val:
        # Hold out whole subjects from Train for model selection, leaving the
        # official Validation split untouched.
        subs = np.unique(train_full.subjects())
        rng = np.random.default_rng(seed)
        held = set(rng.choice(subs, max(1, int(0.15 * len(subs))), replace=False))
        mask = np.array([s in held for s in train_full.subjects()])
        tr_ds = DaiseeClips(daisee, "Train", args.dimension, args.frames,
                            args.image_size, True, np.flatnonzero(~mask))
        va_ds = DaiseeClips(daisee, "Train", args.dimension, args.frames,
                            args.image_size, False, np.flatnonzero(mask))
    else:
        tr_ds = train_full
        va_ds = DaiseeClips(daisee, "Validation", args.dimension, args.frames,
                            args.image_size, train=False)
    te_ds = DaiseeClips(daisee, "Test", args.dimension, args.frames,
                        args.image_size, train=False)

    dl = lambda ds, sh: DataLoader(ds, batch_size=args.batch_size, shuffle=sh,
                                   num_workers=args.workers, pin_memory=True,
                                   drop_last=sh, persistent_workers=args.workers > 0)
    tr_dl, va_dl, te_dl = dl(tr_ds, True), dl(va_ds, False), dl(te_ds, False)

    n_out = (N_LEVELS - 1) if args.ordinal else N_LEVELS
    model = build_model(n_out, args.encoder_weights, device)
    model.set_encoder_trainable(False)

    counts = np.bincount(tr_ds.labels(), minlength=N_LEVELS).astype(np.float64)
    w = torch.tensor((counts.sum() / np.maximum(counts, 1)) / N_LEVELS,
                     dtype=torch.float32, device=device)
    ce = nn.CrossEntropyLoss(weight=w if args.class_weighted else None,
                             label_smoothing=args.label_smoothing)
    bce = nn.BCEWithLogitsLoss()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * max(1, len(tr_dl)),
        pct_start=0.15)
    scaler = torch.amp.GradScaler(enabled=args.amp)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best = {"val_accuracy": -1.0}
    for epoch in range(args.epochs):
        if epoch == args.freeze_epochs:
            model.set_encoder_trainable(True)
            for g in opt.param_groups:
                g["lr"] *= args.unfreeze_lr_scale
            print(f"  unfroze encoder at epoch {epoch}", flush=True)

        model.train()
        t0 = time.perf_counter()
        for xb, yb in tr_dl:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.split(":")[0], enabled=args.amp):
                out = model(xb)
                loss = (bce(out, cumulative_targets(yb, device)) if args.ordinal
                        else ce(out, yb))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            scaler.step(opt)
            scaler.update()
            sched.step()

        va = evaluate(model, va_dl, args.ordinal, device, args.amp)
        print(f"  seed {seed} epoch {epoch:3d}: valAcc={va['accuracy']*100:5.2f}% "
              f"valQWK={va['qwk']:+.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)

        if va["accuracy"] > best["val_accuracy"]:
            te = evaluate(model, te_dl, args.ordinal, device, args.amp)
            best = {"val_accuracy": va["accuracy"], "epoch": epoch,
                    "validation": va, "test": te}
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "config": vars(args)},
                       CKPT_DIR / f"{args.dimension.lower()}_seed{seed}.pt")
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--daisee-dir", default="data/raw/daisee")
    ap.add_argument("--dimension", default="Engagement")
    ap.add_argument("--out", default=OUT_PATH)
    ap.add_argument("--encoder-weights", default=None,
                    help="path to a face-pretrained ResNet-18 checkpoint")
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--freeze-epochs", type=int, default=3)
    ap.add_argument("--unfreeze-lr-scale", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--clip-grad", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--ordinal", action="store_true", default=True)
    ap.add_argument("--no-ordinal", dest="ordinal", action="store_false")
    ap.add_argument("--class-weighted", action="store_true", default=False,
                    help="optimises balanced performance; lowers raw accuracy, "
                         "which is what published DAiSEE numbers report")
    ap.add_argument("--subject-val", action="store_true",
                    help="hold out whole subjects from Train for selection")
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    args = ap.parse_args()

    if torch.cuda.is_available():
        device = "cuda"
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"device: {name} ({vram:.0f} GB)")
    elif torch.backends.mps.is_available():
        device, args.amp = "mps", False
        print("device: mps (AMP disabled)")
    else:
        device, args.amp = "cpu", False
        print("device: cpu -- this will be slow; the point of this script is a GPU")

    runs = [run_seed(args, s, device) for s in range(args.seeds)]
    accs = np.array([r["test"]["accuracy"] for r in runs])
    qwks = np.array([r["test"]["qwk"] for r in runs])

    summary = {
        "dimension": args.dimension,
        "config": {k: v for k, v in vars(args).items()},
        "runs": runs,
        "test_accuracy_mean": float(accs.mean()),
        "test_accuracy_std": float(accs.std()),
        "test_qwk_mean": float(qwks.mean()),
        "test_qwk_std": float(qwks.std()),
        "majority_accuracy": runs[0]["test"]["majority_accuracy"],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{args.dimension}: test accuracy "
          f"{accs.mean()*100:.2f}% +/- {accs.std()*100:.2f} "
          f"(majority {summary['majority_accuracy']*100:.2f}%), "
          f"QWK {qwks.mean():+.3f} +/- {qwks.std():.3f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
