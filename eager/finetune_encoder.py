"""Task-specific fine-tuning of the visual encoder, the part published methods do.

Our earlier comparison used ImageNet features as a frozen extractor and found
them worse than blendshapes. That is not the architecture the published DAiSEE
results use: they fine-tune the encoder on DAiSEE itself, so the representation
becomes task-specific rather than generic. This module tests that directly.

Full end-to-end fine-tuning of ResNet-18 over ~137k frames is impractical on CPU,
so the network is split. Blocks conv1-layer3 stay frozen and their activations
are cached once; layer4 -- 8.4M of ResNet-18's 11.7M parameters, and the block
that carries the most task-specific representation -- is then trained together
with a temporal head on those cached activations. This is partial fine-tuning,
and the paper says so; it is a lower bound on what full fine-tuning would give,
not a substitute for it.

Two stages:

    python -m eager.finetune_encoder cache     # layer3 activations -> disk
    python -m eager.finetune_encoder train     # fine-tune layer4 + head
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from eager.deep_features import load_encoder, preprocess
from eager.per_dimension_eval import DIMENSIONS, raw_levels

warnings.filterwarnings("ignore")

CACHE_DIR = Path("results/eager/layer3_cache")
OUT_PATH = "results/eager/finetune_encoder.json"
SEED = 42
N_LEVELS = 4
SPLITS = {"Train": "tr", "Validation": "va", "Test": "te"}

# layer3 output for a 160px input: [256, 10, 10]. Pooled to [256, 5, 5] before
# caching, which cuts the cache 4x and still leaves layer4 spatial input.
POOLED_HW = 5


class Layer3Extractor(nn.Module):
    def __init__(self, resnet):
        super().__init__()
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.body = nn.Sequential(resnet.layer1, resnet.layer2, resnet.layer3)
        self.pool = nn.AdaptiveAvgPool2d(POOLED_HW)

    def forward(self, x):
        return self.pool(self.body(self.stem(x)))


_EXTRACTOR = None


def _worker(args):
    """Cache one clip's layer3 activations. Encoder is process-global."""
    global _EXTRACTOR
    if _EXTRACTOR is None:
        resnet = load_encoder()
        _EXTRACTOR = Layer3Extractor(resnet).eval()
    vpath, T, size = args
    if vpath is None:
        return None
    try:
        import cv2
        cap = cv2.VideoCapture(vpath)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        if total <= 0:
            cap.release()
            return None
        want = {int(i) for i in np.linspace(0, total - 1, num=T, dtype=int)}
        frames, i = [], 0
        ok, frame = cap.read()
        while ok:
            if i in want:
                frames.append(frame)
            i += 1
            ok, frame = cap.read()
        cap.release()
        if not frames:
            return None
        while len(frames) < T:
            frames.append(frames[-1])
        with torch.no_grad():
            return _EXTRACTOR(preprocess(frames[:T], size)).numpy().astype(np.float16)
    except Exception:
        return None


def do_cache(daisee_dir: Path, T: int, size: int, workers: int) -> None:
    from eager.daisee import parse_labels
    from eager.daisee_ingest import _index_videos

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for split, key in SPLITS.items():
        out_path = CACHE_DIR / f"{key}.npy"
        if out_path.exists():
            print(f"{split}: cached already at {out_path}")
            continue
        rows = parse_labels(daisee_dir / "Labels" / f"{split}Labels.csv")
        index = _index_videos(daisee_dir / "DataSet" / split)
        paths = [str(index[Path(c).stem]) if Path(c).stem in index else None
                 for c, _ in rows]

        t0 = time.perf_counter()
        ctx = get_context("spawn")
        with ctx.Pool(processes=workers) as pool:
            acts = pool.map(_worker, [(p, T, size) for p in paths], chunksize=8)

        dropped = sum(a is None for a in acts)
        shape = (T, 256, POOLED_HW, POOLED_HW)
        # Zero-fill unreadable clips so row order still matches the label file.
        arr = np.stack([a if a is not None else np.zeros(shape, np.float16)
                        for a in acts])
        np.save(out_path, arr)
        print(f"{split}: {arr.shape} dropped={dropped} "
              f"{time.perf_counter()-t0:.0f}s -> {out_path}", flush=True)


class FineTuneHead(nn.Module):
    """Trainable layer4 + temporal pooling + classifier.

    Frames are folded into the batch for layer4, then unfolded so the temporal
    head sees a proper [B, T, 512] sequence.
    """

    def __init__(self, resnet, n_out: int, hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        self.layer4 = resnet.layer4
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.temporal = nn.Sequential(
            nn.Conv1d(512, hidden, 3, padding=1),
            nn.BatchNorm1d(hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, 3, padding=2, dilation=2),
            nn.BatchNorm1d(hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
        )
        self.head = nn.Linear(hidden, n_out)

    def forward(self, x):                       # x: [B, T, 256, H, W]
        B, T = x.shape[:2]
        f = self.pool(self.layer4(x.flatten(0, 1))).flatten(1)   # [B*T, 512]
        f = f.view(B, T, -1).transpose(1, 2)                     # [B, 512, T]
        return self.head(self.temporal(f).mean(dim=2))


def cumulative_targets(y):
    ks = torch.arange(N_LEVELS - 1, device=y.device).unsqueeze(0)
    return (y.unsqueeze(1) > ks).float()


def decode_cumulative(logits):
    p = torch.sigmoid(logits).cpu().numpy()
    return (np.minimum.accumulate(p, axis=1) >= 0.5).sum(axis=1).astype(int)


def evaluate(y, pred):
    counts = np.bincount(y, minlength=N_LEVELS)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "qwk": float(cohen_kappa_score(y, pred, weights="quadratic")),
        "majority_accuracy": float(
            accuracy_score(y, np.full_like(y, int(counts.argmax())))),
    }


def do_train(dims, epochs, lr, batch_size, ordinal) -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(8)

    acts = {s: np.load(CACHE_DIR / f"{k}.npy", mmap_mode="r")
            for s, k in SPLITS.items()}
    labels = {s: raw_levels(s) for s in SPLITS}
    results = {}

    for dim in dims:
        y = {s: labels[s][dim].to_numpy().astype(int) for s in SPLITS}
        resnet = load_encoder()
        # load_encoder disables autograd globally for the frozen-extraction path;
        # training needs it back on.
        torch.set_grad_enabled(True)
        n_out = (N_LEVELS - 1) if ordinal else N_LEVELS
        model = FineTuneHead(resnet, n_out)
        for p in model.parameters():
            p.requires_grad_(True)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

        counts = np.bincount(y["Train"], minlength=N_LEVELS).astype(np.float64)
        w = torch.tensor((counts.sum() / np.maximum(counts, 1)) / N_LEVELS,
                         dtype=torch.float32)
        ce, bce = nn.CrossEntropyLoss(weight=w), nn.BCEWithLogitsLoss()

        def predict(split):
            model.eval()
            outs = []
            with torch.no_grad():
                for i in range(0, len(acts[split]), batch_size):
                    xb = torch.tensor(np.asarray(acts[split][i:i + batch_size]),
                                      dtype=torch.float32)
                    outs.append(model(xb))
            logits = torch.cat(outs)
            return (decode_cumulative(logits) if ordinal
                    else logits.argmax(dim=1).numpy())

        best = {"val_accuracy": -1.0}
        n = len(acts["Train"])
        for epoch in range(epochs):
            model.train()
            perm = np.random.permutation(n)
            t0 = time.perf_counter()
            for i in range(0, n, batch_size):
                idx = np.sort(perm[i:i + batch_size])
                xb = torch.tensor(np.asarray(acts["Train"][idx]), dtype=torch.float32)
                yb = torch.tensor(y["Train"][idx], dtype=torch.long)
                opt.zero_grad()
                out = model(xb)
                loss = bce(out, cumulative_targets(yb)) if ordinal else ce(out, yb)
                loss.backward()
                opt.step()

            va = evaluate(y["Validation"], predict("Validation"))
            print(f"  {dim} epoch {epoch}: valAcc={va['accuracy']*100:5.2f}% "
                  f"({time.perf_counter()-t0:.0f}s)", flush=True)
            if va["accuracy"] > best["val_accuracy"]:
                best = {"val_accuracy": va["accuracy"], "epoch": epoch,
                        "validation": va, "test": evaluate(y["Test"], predict("Test"))}

        results[dim] = best
        print(f"{dim}: best testAcc={best['test']['accuracy']*100:.2f}% "
              f"QWK={best['test']['qwk']:+.3f}", flush=True)

    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump({
            "method": "partial fine-tuning: conv1-layer3 frozen and cached, "
                      "layer4 + TCN head trained on DAiSEE",
            "note": "a lower bound on full end-to-end fine-tuning, not a substitute",
            "ordinal_head": ordinal,
            "seed": SEED,
            "dimensions": results,
        }, f, indent=2)
    print(f"\nwrote {OUT_PATH}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["cache", "train"])
    ap.add_argument("--daisee-dir", default="data/raw/daisee")
    ap.add_argument("--frames-per-clip", type=int, default=16)
    ap.add_argument("--image-size", type=int, default=160)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--dimensions", nargs="*", default=DIMENSIONS)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--ordinal", action="store_true")
    args = ap.parse_args()

    if args.stage == "cache":
        do_cache(Path(args.daisee_dir), args.frames_per_clip, args.image_size,
                 args.workers)
    else:
        do_train(args.dimensions, args.epochs, args.lr, args.batch_size, args.ordinal)


if __name__ == "__main__":
    main()
