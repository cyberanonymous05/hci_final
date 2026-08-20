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
from torch.utils.data import Dataset

from eager.daisee import parse_labels
from eager.daisee_ingest import _index_videos
from eager.deep_features import IMAGENET_MEAN, IMAGENET_STD, ResNet18, load_encoder
from eager.face_crop import crop_frames

N_LEVELS = 4
# All four dimensions label the *same* clips, so training them one at a time
# runs four forward/backward passes over identical frames. --multitask puts four
# ordinal heads on one shared encoder instead: a quarter of the compute, and the
# single model the served system actually wants (one inference, four outputs).
DIMENSIONS = ("Engagement", "Boredom", "Confusion", "Frustration")
OUT_PATH = "results/eager/gpu_train.json"
CKPT_DIR = Path("results/eager/gpu_checkpoints")
MAX_DECODE_THREADS = 12  # see ThreadedClipLoader: 16-20 threads still helped in
                         # benchmarking but >=24 crashed ffmpeg's internal thread
                         # pool (RLIMIT_NPROC); 12 already saturates throughput.

# The cap above is about ffmpeg, and the cached path never opens a video: it
# reads a memmap and augments with cv2, both of which release the GIL. Measured
# on this box mid-run, the loader held the GPU at ~71% with 12 threads while
# using only 7.6 of 24 cores -- input-bound with cores to spare. Raising the cap
# for the cached path alone keeps the ffmpeg protection exactly where it is
# needed. Still bounded, not unbounded: thread count past the core count buys
# contention rather than throughput.
MAX_CACHE_THREADS = 20


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _augment_frames(frames: list, size: int, train: bool) -> torch.Tensor:
    """Shared crop/flip/colour/resize path for both the on-the-fly decoder and
    the frame cache, so the two cannot silently diverge in what they feed the
    model. `frames` are BGR, any common resolution; output is [T,3,size,size]
    uint8 (normalised later, on GPU -- see to_device_normalised)."""
    import cv2

    T = len(frames)
    if train:
        # One crop/flip/jitter decision per clip, applied to all its frames, so
        # temporal structure is not destroyed by per-frame transforms.
        scale = np.random.uniform(0.85, 1.0)
        fx = np.random.uniform(0, 1 - scale)
        fy = np.random.uniform(0, 1 - scale)
        flip = np.random.rand() < 0.5
        brightness = np.random.uniform(0.85, 1.15)
        contrast = np.random.uniform(0.85, 1.15)

    out = np.empty((T, size, size, 3), np.uint8)
    for k, f in enumerate(frames):
        if train:
            h, w = f.shape[:2]
            ch, cw = int(h * scale), int(w * scale)
            y0, x0 = int(fy * h), int(fx * w)
            f = f[y0:y0 + ch, x0:x0 + cw]
            if flip:
                f = f[:, ::-1]
        f = cv2.resize(f, (size, size))
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        if train:
            rgb = rgb.astype(np.float32) / 255.0
            rgb = np.clip((rgb - 0.5) * contrast + 0.5 * brightness, 0, 1)
            rgb = (rgb * 255.0).round()
        out[k] = rgb.astype(np.uint8)

    # uint8 over the worker->trainer boundary, normalised on the GPU instead.
    # As float32 one full-scale batch is 294 MiB and /dev/shm is 64 MiB by
    # default in a container, so this path OOMs the *shared memory* long before
    # the GPU. uint8 is a quarter of that, and the frames were uint8 to begin
    # with, so nothing is lost.
    return torch.from_numpy(out.transpose(0, 3, 1, 2).copy())


def _clip_items(daisee_dir: Path, split: str, dimension: str,
                indices: np.ndarray | None, limit: int | None) -> list:
    """(video_path, level, subject) rows shared by DaiseeClips and the cache
    builder, so both walk the DAiSEE labels/video index identically.

    `dimension="all"` makes `level` a 4-vector over DIMENSIONS instead of an int,
    which is what the multi-task path consumes; every other caller is unchanged.
    """
    rows = parse_labels(daisee_dir / "Labels" / f"{split}Labels.csv")
    index = _index_videos(daisee_dir / "DataSet" / split)
    import pandas as pd
    df = pd.read_csv(daisee_dir / "Labels" / f"{split}Labels.csv")
    df.columns = [c.strip() for c in df.columns]

    multi = dimension == "all"
    levels = df[list(DIMENSIONS)].to_numpy() if multi else df[dimension].to_numpy()

    items = []
    for (clip_id, _), level in zip(rows, levels):
        p = index.get(Path(clip_id).stem) or index.get(clip_id)
        if p is not None:
            items.append((str(p),
                          level.astype(np.int64) if multi else int(level),
                          str(clip_id)[:6]))
    # Truncate before subsetting so `indices` computed against a limited
    # train_full stay valid.
    if limit is not None:
        items = items[:limit]
    if indices is not None:
        items = [items[i] for i in indices]
    return items


class DaiseeClips(Dataset):
    """Decodes clips on demand so augmentation can act on raw frames.

    For a run touching each clip once or twice this is simplest. For the
    40-epoch x 3-seed full-scale run it re-decodes the same 5,358 clips up to
    120 times; CachedFrames below exists for that case.
    """

    def __init__(self, daisee_dir: Path, split: str, dimension: str, T: int,
                 size: int, train: bool, indices: np.ndarray | None = None,
                 limit: int | None = None):
        self.items = _clip_items(daisee_dir, split, dimension, indices, limit)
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
            return torch.zeros(self.T, 3, self.size, self.size,
                               dtype=torch.uint8), level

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
            return torch.zeros(self.T, 3, self.size, self.size,
                               dtype=torch.uint8), level
        while len(frames) < self.T:
            frames.append(frames[-1])
        frames = frames[:self.T]

        return _augment_frames(frames, self.size, self.train), level


CACHE_FRAME_SIZE = 288  # comfortably above every --image-size this project uses
                        # (160, 224) even after the 0.85x crop, so one cache
                        # serves the baseline and full-scale configs alike.


def cache_dir_for(cache_root: Path, split: str, T: int,
                  face_crop: bool = False) -> Path:
    # Cropped and uncropped caches must not collide: the uncropped runs are
    # already reported, and the whole point of --face-crop is to compare
    # against them.
    return cache_root / f"{split}_T{T}_S{CACHE_FRAME_SIZE}{'_FC' if face_crop else ''}"


def build_frame_cache(daisee_dir: Path, cache_root: Path, split: str, T: int,
                      threads: int = MAX_DECODE_THREADS,
                      face_crop: bool = False) -> Path:
    """Decode every labelled clip in `split` once, at CACHE_FRAME_SIZE, and
    memory-map the result. Reused across every epoch, every seed, and every
    dimension (Engagement/Boredom/Confusion/Frustration all label the same
    clips), instead of re-decoding on every one of up to 120 epoch passes.

    Trades away per-epoch temporal jitter (frames are the fixed evenly-spaced
    T positions, decoded once) for that reuse. Spatial augmentation (crop,
    flip, colour) still varies every epoch -- _augment_frames runs at train
    time against the cached frames exactly as it would against freshly
    decoded ones.
    """
    import cv2

    out_dir = cache_dir_for(cache_root, split, T, face_crop)
    meta_path = out_dir / "meta.json"
    # dimension doesn't affect which clips/frames are cached (only the label
    # does), so any dimension's item list gives the same video set.
    items = _clip_items(daisee_dir, split, "Engagement", None, None)
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("n") == len(items) and meta.get("T") == T:
            return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    n = len(items)
    frames_mm = np.lib.format.open_memmap(
        out_dir / "frames.npy", mode="w+",
        dtype=np.uint8, shape=(n, T, CACHE_FRAME_SIZE, CACHE_FRAME_SIZE, 3))

    def decode_one(i):
        path = items[i][0]
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        if total <= 0:
            cap.release()
            return i, None, False
        want = set(np.linspace(0, total - 1, num=T).astype(int).tolist())
        frames, j = [], 0
        ok, frame = cap.read()
        while ok:
            if j in want:
                # Kept at source resolution: the face box is measured in these
                # pixels, and pre-resizing to a square would distort it.
                frames.append(frame)
            j += 1
            ok, frame = cap.read()
        cap.release()
        if not frames:
            return i, None, False
        while len(frames) < T:
            frames.append(frames[-1])
        frames = frames[:T]

        if face_crop:
            frames, found = crop_frames(frames, CACHE_FRAME_SIZE)
        else:
            frames = [cv2.resize(f, (CACHE_FRAME_SIZE, CACHE_FRAME_SIZE))
                      for f in frames]
            found = False
        return i, np.stack(frames), found

    import concurrent.futures as cf
    t0 = time.perf_counter()
    n_bad = n_noface = 0
    with cf.ThreadPoolExecutor(min(threads, MAX_DECODE_THREADS)) as ex:
        for i, arr, found in ex.map(decode_one, range(n)):
            if arr is None:
                n_bad += 1
                continue
            if face_crop and not found:
                n_noface += 1
            frames_mm[i] = arr
    frames_mm.flush()
    meta_path.write_text(json.dumps({
        "n": n, "T": T, "cache_frame_size": CACHE_FRAME_SIZE,
        "unreadable_clips": n_bad,
        "face_crop": face_crop,
        # Clips that fell back to a centre crop. Reported because it bounds how
        # much of a cropped-cache result is actually about cropped faces.
        "no_face_clips": n_noface if face_crop else None,
        "seconds": round(time.perf_counter() - t0, 1),
    }))
    extra = (f", {n_noface} no-face -> centre crop" if face_crop else "")
    print(f"  cached {split} T={T}{' face-cropped' if face_crop else ''}: "
          f"{n} clips ({n_bad} unreadable{extra}) in "
          f"{time.perf_counter()-t0:.0f}s -> {out_dir}", flush=True)
    return out_dir


class ConcatClips(Dataset):
    """Two clip datasets read as one, for --pool-train-val.

    Only the surface run_seed and ThreadedClipLoader actually use -- length,
    indexing, labels, subjects -- rather than the full Dataset API, matching
    DaiseeClips and CachedClips.
    """

    def __init__(self, a, b):
        self.a, self.b = a, b

    def __len__(self):
        return len(self.a) + len(self.b)

    def __getitem__(self, i):
        return self.a[i] if i < len(self.a) else self.b[i - len(self.a)]

    def labels(self) -> np.ndarray:
        return np.concatenate([self.a.labels(), self.b.labels()])

    def subjects(self) -> np.ndarray:
        return np.concatenate([self.a.subjects(), self.b.subjects()])


class CachedClips(Dataset):
    """Reads pre-decoded frames from build_frame_cache instead of the video
    files. Same public surface as DaiseeClips so run_seed can use either."""

    def __init__(self, daisee_dir: Path, cache_root: Path, split: str,
                 dimension: str, T: int, size: int, train: bool,
                 indices: np.ndarray | None = None, limit: int | None = None,
                 face_crop: bool = False):
        cache = cache_dir_for(cache_root, split, T, face_crop)
        meta = json.loads((cache / "meta.json").read_text())
        self._frames = np.load(cache / "frames.npy", mmap_mode="r")
        assert meta["T"] == T, f"cache built for T={meta['T']}, need T={T}"

        # _clip_items must walk the same clip order the cache was built with
        # (both come from _clip_items with dimension="Engagement" internally,
        # since that's what build_frame_cache used) -- row i here always means
        # frame-cache row i.
        all_items = _clip_items(daisee_dir, split, dimension, None, None)
        assert len(all_items) == meta["n"], (
            f"cache has {meta['n']} clips but the label file now has "
            f"{len(all_items)}; rebuild the cache")
        rows = list(range(len(all_items)))
        if limit is not None:
            rows, all_items = rows[:limit], all_items[:limit]
        if indices is not None:
            rows = [rows[i] for i in indices]
            all_items = [all_items[i] for i in indices]
        self.items = [(row, lvl, subj) for row, (_, lvl, subj)
                     in zip(rows, all_items)]
        self.size, self.train = size, train

    def __len__(self):
        return len(self.items)

    def subjects(self) -> np.ndarray:
        return np.array([s for _, _, s in self.items])

    def labels(self) -> np.ndarray:
        return np.array([y for _, y, _ in self.items])

    def __getitem__(self, i):
        row, level, _ = self.items[i]
        frames = [self._frames[row, t] for t in range(self._frames.shape[1])]
        return _augment_frames(frames, self.size, self.train), level


def to_device_normalised(xb: torch.Tensor, device: str) -> torch.Tensor:
    """uint8 [B,T,3,H,W] -> ImageNet-normalised float on `device`.

    The counterpart to DaiseeClips returning uint8: the scale-and-standardise
    step the dataset used to do, moved onto the GPU where it is free.
    """
    xb = xb.to(device, non_blocking=True).float().div_(255.0)
    mean = torch.as_tensor(IMAGENET_MEAN, device=xb.device).view(1, 1, 3, 1, 1)
    std = torch.as_tensor(IMAGENET_STD, device=xb.device).view(1, 1, 3, 1, 1)
    return (xb - mean) / std


class ThreadedClipLoader:
    """Decodes a batch's clips concurrently on threads, in-process.

    torch.utils.data.DataLoader's multiprocessing workers pass every batch
    through /dev/shm, which containers commonly cap at 64 MiB -- well under one
    full-scale batch (73.5 MiB uint8), so num_workers>0 there just traded an OOM
    for a crash. Threads avoid that path entirely: cv2's decode releases the
    GIL (benchmarked ~3x speedup at 12 threads on this box, saturating there),
    and nothing crosses a process boundary, so there is no shared-memory limit
    to hit. Mirrors the DataLoader surface (__iter__/__len__) this file uses,
    not the full API.
    """

    def __init__(self, ds, batch_size: int, shuffle: bool, drop_last: bool,
                 threads: int, cached: bool = False):
        self.ds, self.batch_size, self.shuffle = ds, batch_size, shuffle
        self.drop_last = drop_last
        # Which ceiling applies depends on whether ffmpeg is in the loop at all.
        cap = MAX_CACHE_THREADS if cached else MAX_DECODE_THREADS
        self.threads = max(1, min(threads, cap))
        self._pool = None

    def __len__(self):
        n = len(self.ds)
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

    def __iter__(self):
        import concurrent.futures as cf
        n = len(self.ds)
        order = np.random.permutation(n) if self.shuffle else np.arange(n)
        if self._pool is None:
            self._pool = cf.ThreadPoolExecutor(self.threads)

        def submit(start):
            idx = order[start:start + self.batch_size]
            if self.drop_last and len(idx) < self.batch_size:
                return None
            return [self._pool.submit(self.ds.__getitem__, int(i)) for i in idx]

        # Double-buffered: batch i+1's decode is submitted to the thread pool
        # before batch i's results are consumed, so it runs *during* the GPU
        # step on batch i instead of before it. With the frame cache, decode is
        # comparable to or faster than one GPU step, so this is what turns
        # "decode, then compute" into steady-state GPU-bound training.
        starts = list(range(0, n, self.batch_size))
        next_futs = submit(starts[0]) if starts else None
        for pos, _ in enumerate(starts):
            futs = next_futs
            if futs is None:
                break
            next_futs = (submit(starts[pos + 1]) if pos + 1 < len(starts) else None)
            items = [f.result() for f in futs]
            xb = torch.stack([x for x, _ in items])
            # np.array first so this handles both an int label per clip ([B])
            # and the multi-task 4-vector ([B,4]) without a branch.
            yb = torch.as_tensor(np.array([y for _, y in items]),
                                 dtype=torch.long)
            if torch.cuda.is_available():
                xb = xb.pin_memory()
            yield xb, yb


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


def encoder_dim(encoder: nn.Module) -> int:
    """Width of `encoder.embed()`, measured rather than assumed.

    ResNet-18 gives 512, but no standard VGGFace2 ResNet-18 checkpoint exists --
    the published face encoders are ResNet-50/SE-ResNet-50 (2048) or FaceNet's
    InceptionResnetV1 (512). Hardcoding 512 would silently mis-shape the
    temporal head for half of them.
    """
    was_training = encoder.training
    encoder.eval()
    with torch.no_grad():
        # 160px, not a token 64px: InceptionResnetV1 downsamples hard enough
        # that a small probe collapses to a 2x2 feature map and its 3x3 conv
        # raises. 160 is FaceNet's native size and fine for ResNet-18 too.
        d = encoder.embed(torch.zeros(2, 3, 160, 160)).shape[-1]
    encoder.train(was_training)
    return int(d)


class ClipModel(nn.Module):
    def __init__(self, encoder: ResNet18, n_out: int, hidden: int = 256,
                 dropout: float = 0.4):
        super().__init__()
        self.encoder = encoder
        self.temporal = TemporalTCN(encoder_dim(encoder), hidden, n_out, dropout)
        self._encoder_trainable = True

    def set_encoder_trainable(self, flag: bool):
        for p in self.encoder.parameters():
            p.requires_grad_(flag)
        self._encoder_trainable = flag
        if self.training:
            self.encoder.train(flag)

    def train(self, mode: bool = True):
        """Keep a frozen encoder in eval mode.

        requires_grad_(False) stops gradients but not BatchNorm: in train mode the
        running statistics keep updating, so a "frozen" encoder still drifts away
        from its pretrained calibration during warm-up. That defeats the point of
        freezing, so the encoder follows its trainable flag rather than the parent.
        """
        super().train(mode)
        if mode and not self._encoder_trainable:
            self.encoder.eval()
        return self

    def forward(self, x):                      # [B, T, 3, H, W]
        B, T = x.shape[:2]
        f = self.encoder.embed(x.flatten(0, 1)).view(B, T, -1)
        return self.temporal(f)


def build_model(n_out: int, weights: str | None, device: str,
                arch: str = "resnet18") -> ClipModel:
    if arch == "facenet":
        # Face-pretrained arm (runbook step 3). Its own loader: the weights are
        # a whole different architecture, not a ResNet-18 state_dict.
        from eager.facenet_encoder import build_facenet_encoder
        encoder = build_facenet_encoder(weights)
    elif weights is None:
        encoder = load_encoder()
    else:
        encoder = _load_custom(weights)
    torch.set_grad_enabled(True)
    return ClipModel(encoder, n_out).to(device)


MIN_ENCODER_LOAD_FRACTION = 0.5


def _load_custom(path: str) -> ResNet18:
    """Load a non-ImageNet ResNet-18 checkpoint, e.g. a face-pretrained one.

    Face-pretrained weights (VGGFace2, MS-Celeb) are the single largest expected
    gain over ImageNet initialisation for this task, so unknown/extra keys are
    tolerated rather than fatal. Two things are *not* tolerated, because both
    look like a disappointing result rather than a broken run:

      * A checkpoint whose keys never match (different prefix convention) would
        leave a randomly-initialised encoder. Common wrappers are stripped, and
        anything below MIN_ENCODER_LOAD_FRACTION raises instead of training on
        noise for six hours.
      * A face checkpoint's classifier is sized for its identity count (VGGFace2
        has 8631) and `load_state_dict` raises on shape mismatch even with
        strict=False. `embed()` never uses fc, so mismatched tensors are dropped
        rather than being allowed to abort the run.
    """
    model = ResNet18()
    ref = model.state_dict()

    sd = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("state_dict", "model_state_dict", "model", "net"):
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
            sd = sd[key]
            break

    def strip(k: str) -> str:
        for prefix in ("module.", "backbone.", "encoder.", "features.", "base."):
            if k.startswith(prefix):
                k = k[len(prefix):]
        return k

    cleaned, dropped_shape = {}, []
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        k = strip(k)
        if k in ref and ref[k].shape != v.shape:
            dropped_shape.append(k)      # e.g. fc.* sized for another label set
            continue
        cleaned[k] = v

    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    matched = [k for k in ref if k in cleaned]
    # Ignore fc when judging coverage: embed() stops at avgpool, so a checkpoint
    # that carries every conv/bn but no classifier is fully usable here.
    body = [k for k in ref if not k.startswith("fc.")]
    body_matched = [k for k in matched if not k.startswith("fc.")]
    frac = len(body_matched) / max(1, len(body))

    print(f"loaded {path}: matched {len(body_matched)}/{len(body)} encoder "
          f"tensors ({frac:.0%}), {len(missing)} missing, {len(unexpected)} "
          f"unexpected, {len(dropped_shape)} dropped for shape mismatch",
          flush=True)
    if frac < MIN_ENCODER_LOAD_FRACTION:
        sample = list(sd)[:5]
        raise SystemExit(
            f"only {frac:.0%} of the encoder loaded from {path} -- the encoder "
            f"would be mostly random, which reads as a weak result rather than "
            f"a broken one. Checkpoint keys start with: {sample}")
    return model


# ---------------------------------------------------------------------------
# Train / evaluate
# ---------------------------------------------------------------------------

def cumulative_targets(y, device, smoothing: float = 0.0):
    """Frank-Hall cumulative targets, optionally label-smoothed.

    `label_smoothing` is a CrossEntropyLoss argument, so it silently did nothing
    on the ordinal path (the default). Smoothing the 0/1 cumulative targets is the
    BCE equivalent and keeps the flag meaningful in both modes.
    """
    # Broadcasting on the trailing axis so one implementation covers the
    # single-task labels ([B] -> [B,K-1]) and the multi-task ones
    # ([B,D] -> [B,D,K-1]).
    ks = torch.arange(N_LEVELS - 1, device=device)
    t = (y.unsqueeze(-1) > ks).float()
    if smoothing > 0:
        t = t * (1.0 - smoothing) + 0.5 * smoothing
    return t


def decode(logits, ordinal: bool) -> np.ndarray:
    """Logits -> integer level. Detaches so this is safe to call outside no_grad."""
    logits = logits.detach()
    if not ordinal:
        return logits.argmax(dim=-1).cpu().numpy()
    # Cumulative probabilities must be non-increasing in k for the level readout
    # to be coherent; independently-produced logits do not guarantee that.
    # Operating on the trailing axis keeps this correct for both [B,K-1] and the
    # multi-task [B,D,K-1].
    p = torch.sigmoid(logits).float().cpu().numpy()
    return (np.minimum.accumulate(p, axis=-1) >= 0.5).sum(axis=-1).astype(int)


def metrics(y, pred) -> dict:
    counts = np.bincount(y, minlength=N_LEVELS)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "qwk": float(cohen_kappa_score(y, pred, weights="quadratic")),
        "majority_accuracy": float(
            accuracy_score(y, np.full_like(y, int(counts.argmax())))),
    }


def as_per_dimension(out, n_dims: int):
    """Flat head output [B, D*(K-1)] -> [B, D, K-1].

    The head stays a single Linear so nothing about the encoder or the optimiser
    groups changes; the four tasks are just a view over its outputs.
    """
    # reshape, not view: an encoder or head that returns a non-contiguous tensor
    # would make view() raise rather than silently misread, but reshape costs
    # nothing here and removes the failure mode entirely.
    return out.reshape(out.shape[0], n_dims, -1) if n_dims > 1 else out


@torch.no_grad()
def evaluate(model, loader, ordinal, device, amp, n_dims: int = 1) -> dict:
    model.eval()
    preds, ys = [], []
    for xb, yb in loader:
        xb = to_device_normalised(xb, device)
        with torch.autocast(device_type=device.split(":")[0], enabled=amp):
            out = as_per_dimension(model(xb), n_dims)
        preds.append(decode(out, ordinal))
        ys.append(yb.numpy())
    y, p = np.concatenate(ys), np.concatenate(preds)
    if n_dims == 1:
        return metrics(y, p)

    # Per-dimension metrics, plus the means used for model selection. Selection
    # is on mean QWK rather than mean accuracy: three of the four dimensions are
    # 79-95% single-class, so a mean over accuracies is mostly a measure of how
    # well the majority class was reproduced and would let Engagement decide the
    # checkpoint for all four.
    per = {d: metrics(y[:, i], p[:, i]) for i, d in enumerate(DIMENSIONS)}
    return {
        "per_dimension": per,
        "accuracy": float(np.mean([m["accuracy"] for m in per.values()])),
        "qwk": float(np.mean([m["qwk"] for m in per.values()])),
        "mean_margin_over_majority": float(np.mean(
            [m["accuracy"] - m["majority_accuracy"] for m in per.values()])),
    }


def run_seed(args, seed: int, device: str) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    daisee = Path(args.daisee_dir)
    lim = args.limit

    if args.cache:
        cache_root = Path(args.cache_dir)
        for split in ("Train", "Validation", "Test"):
            build_frame_cache(daisee, cache_root, split, args.frames,
                              face_crop=args.face_crop)
        Clips = lambda split, tr, idx=None: CachedClips(
            daisee, cache_root, split, args.dimension, args.frames,
            args.image_size, tr, idx, lim, face_crop=args.face_crop)
    else:
        if args.face_crop:
            raise SystemExit(
                "--face-crop requires --cache: detecting the face box costs "
                "more than decoding, so re-running it every epoch is wasteful. "
                "Add --cache.")
        Clips = lambda split, tr, idx=None: DaiseeClips(
            daisee, split, args.dimension, args.frames, args.image_size,
            tr, idx, lim)

    train_full = Clips("Train", True)

    if args.pool_train_val:
        # Train on Train+Validation. Data volume is the binding constraint here
        # -- 5,358 clips against an 11.7M-parameter encoder, which is what the
        # epoch-8 peak says -- and Validation adds 1,429 (+27%).
        #
        # The cost is that there is then NO held-out set to select on, so this
        # takes the final epoch's weights rather than the best. That is only
        # honest if the epoch budget was fixed beforehand on data this run does
        # not train on; run the schedule sweep first and pass its answer as
        # --epochs. Selecting the budget *and* pooling would be selection on
        # Test by a longer route.
        tr_ds = ConcatClips(train_full, Clips("Validation", True))
        va_ds = None
    elif args.subject_val:
        # Hold out whole subjects from Train for model selection, leaving the
        # official Validation split untouched.
        subs = np.unique(train_full.subjects())
        rng = np.random.default_rng(seed)
        held = set(rng.choice(subs, max(1, int(0.15 * len(subs))), replace=False))
        mask = np.array([s in held for s in train_full.subjects()])
        tr_ds = Clips("Train", True, np.flatnonzero(~mask))
        va_ds = Clips("Train", False, np.flatnonzero(mask))
    else:
        tr_ds = train_full
        va_ds = Clips("Validation", False)
    te_ds = Clips("Test", False)

    dl = lambda ds, sh: ThreadedClipLoader(ds, args.batch_size, shuffle=sh,
                                           drop_last=sh, threads=args.workers,
                                           cached=args.cache)
    tr_dl, te_dl = dl(tr_ds, True), dl(te_ds, False)
    va_dl = dl(va_ds, False) if va_ds is not None else None

    n_dims = len(DIMENSIONS) if args.multitask else 1
    n_out = ((N_LEVELS - 1) if args.ordinal else N_LEVELS) * n_dims
    model = build_model(n_out, args.encoder_weights, device, args.encoder_arch)
    model.set_encoder_trainable(False)

    # Class weights are defined per dimension; on the multi-task path the label
    # array is [N,D], so flatten to Engagement's column only for the CE weights
    # (which --class-weighted uses on the non-ordinal path alone).
    lab = tr_ds.labels()
    counts = np.bincount(lab[:, 0] if n_dims > 1 else lab,
                         minlength=N_LEVELS).astype(np.float64)
    w = torch.tensor((counts.sum() / np.maximum(counts, 1)) / N_LEVELS,
                     dtype=torch.float32, device=device)
    ce = nn.CrossEntropyLoss(weight=w if args.class_weighted else None,
                             label_smoothing=args.label_smoothing)
    # The ordinal head solves N_LEVELS-1 binary tasks ("level > k"), each with its
    # own imbalance -- on Engagement, task 0 is 5324 positive against 34 negative.
    # CrossEntropyLoss's `weight` cannot reach them, so balance them with the BCE
    # equivalent (pos_weight = negatives/positives per task) rather than leaving
    # --class-weighted inert on the default path.
    pos_weight = None
    if args.class_weighted:
        lv = tr_ds.labels()
        # [D,K-1] on the multi-task path: each dimension's ordinal tasks carry
        # their own imbalance, and broadcasting a single dimension's weights
        # across all four would mis-weight the other three.
        # Reducing over clips only (axis 0) leaves the dimension axis intact:
        # [N] -> scalar per task -> [K-1], and [N,D] -> [D] per task -> [D,K-1].
        pos = np.stack([(lv > k).sum(axis=0) for k in range(N_LEVELS - 1)],
                       axis=-1).astype(np.float64)
        neg = len(lv) - pos
        pw = neg / np.maximum(pos, 1)
        # On Engagement, level 0 is 34/5358 clips (0.6%), so task "level > 0" gets
        # pos_weight ~0.006 -- correct rebalancing, but aggressive enough to be
        # worth seeing rather than discovering as an unexplained accuracy drop.
        print(f"  class-weighted: pos_weight per ordinal task = "
              f"{np.round(pw, 4).tolist()}", flush=True)
        pos_weight = torch.tensor(pw, dtype=torch.float32, device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # Two param groups so the encoder can run at a reduced learning rate. Scaling
    # g["lr"] at the unfreeze epoch does not work: OneCycleLR rewrites every
    # group's lr from its own schedule on the next .step(), so the scaling is gone
    # one batch later and the encoder trains at full lr -- the exact failure mode
    # gradual unfreezing exists to avoid.
    enc_lr = args.lr * args.unfreeze_lr_scale
    opt = torch.optim.AdamW(
        [{"params": list(model.encoder.parameters()), "lr": enc_lr},
         {"params": list(model.temporal.parameters()), "lr": args.lr}],
        lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[enc_lr, args.lr],
        total_steps=args.epochs * max(1, len(tr_dl)), pct_start=0.15)
    scaler = torch.amp.GradScaler(enabled=args.amp)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    # -inf, not -1: the multi-task path selects on QWK, whose range includes -1,
    # so a -1.0 floor could leave `best` never assigned and the run returning a
    # dict with no "test" key after a full training budget was already spent.
    best = {"val_accuracy": float("-inf")}
    for epoch in range(args.epochs):
        if epoch == args.freeze_epochs:
            model.set_encoder_trainable(True)
            print(f"  unfroze encoder at epoch {epoch} "
                  f"(encoder lr = {args.unfreeze_lr_scale}x head lr)", flush=True)

        model.train()
        t0 = time.perf_counter()
        for xb, yb in tr_dl:
            xb = to_device_normalised(xb, device)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.split(":")[0], enabled=args.amp):
                out = as_per_dimension(model(xb), n_dims)
                if args.ordinal:
                    loss = bce(out, cumulative_targets(yb, device,
                                                       args.label_smoothing))
                elif n_dims > 1:
                    # CrossEntropy wants [B,C,...]; sum the four heads' losses so
                    # every dimension contributes equally to the gradient.
                    loss = sum(ce(out[:, i], yb[:, i]) for i in range(n_dims))
                else:
                    loss = ce(out, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            scaler.step(opt)
            scaler.update()
            sched.step()

        if va_dl is None:
            # Pooled Train+Validation: nothing held out, so there is nothing to
            # select on. Report progress and keep the last epoch.
            print(f"  seed {seed} epoch {epoch:3d}: (pooled, no held-out set) "
                  f"({time.perf_counter()-t0:.0f}s)", flush=True)
            continue

        va = evaluate(model, va_dl, args.ordinal, device, args.amp, n_dims)
        print(f"  seed {seed} epoch {epoch:3d}: valAcc={va['accuracy']*100:5.2f}% "
              f"valQWK={va['qwk']:+.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)

        # Single-task selects on accuracy, as every reported run did. Multi-task
        # selects on mean QWK -- see evaluate() for why a mean over four
        # accuracies is the wrong quantity when three of them are near-degenerate.
        score = va["qwk"] if n_dims > 1 else va["accuracy"]
        if score > best["val_accuracy"]:
            te = evaluate(model, te_dl, args.ordinal, device, args.amp, n_dims)
            best = {"val_accuracy": score, "epoch": epoch,
                    "validation": va, "test": te}
            # Tag with the output stem: the baseline, full-scale and
            # face-pretrained runs are all Engagement, so a dimension+seed name
            # alone means each run silently overwrites the previous one's weights.
            tag = Path(args.out).stem
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "config": vars(args)},
                       CKPT_DIR / f"{tag}_{args.dimension.lower()}_seed{seed}.pt")

    if va_dl is None:
        # Test is touched exactly once, at the pre-committed final epoch.
        te = evaluate(model, te_dl, args.ordinal, device, args.amp, n_dims)
        tag = Path(args.out).stem
        torch.save({"model": model.state_dict(), "epoch": args.epochs - 1,
                    "config": vars(args)},
                   CKPT_DIR / f"{tag}_{args.dimension.lower()}_seed{seed}.pt")
        best = {"val_accuracy": None, "epoch": args.epochs - 1,
                "validation": None, "test": te,
                "note": "pooled Train+Validation; no model selection, final epoch"}
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--daisee-dir", default="data/raw/daisee")
    ap.add_argument("--dimension", default="Engagement")
    ap.add_argument("--out", default=OUT_PATH)
    ap.add_argument("--encoder-weights", default=None,
                    help="checkpoint path; a ResNet-18 state_dict for the "
                         "default arch, or FaceNet weights with "
                         "--encoder-arch facenet (defaults to "
                         "model/facenet_vggface2_inceptionresnetv1.pth)")
    ap.add_argument("--encoder-arch", default="resnet18",
                    choices=["resnet18", "facenet"],
                    help="resnet18 = ImageNet baseline; facenet = VGGFace2 "
                         "InceptionResnetV1, the face-pretrained arm "
                         "(runbook step 3)")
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
    ap.add_argument("--workers", type=int, default=12,
                    help="decode threads per split (in-process; see "
                         "ThreadedClipLoader), capped at MAX_DECODE_THREADS")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-offset", type=int, default=0,
                    help="first seed index; --seed-offset 1 --seeds 2 runs "
                         "seeds 1,2 so an existing seed-0 result can be reused "
                         "instead of recomputed")
    ap.add_argument("--limit", type=int, default=None,
                    help="cap clips per split; for smoke-testing the harness "
                         "before committing GPU hours")
    ap.add_argument("--overwrite", action="store_true",
                    help="allow --out to replace an existing results file")
    ap.add_argument("--cache", action="store_true",
                    help="decode each clip once into a memory-mapped frame "
                         "cache (see build_frame_cache) instead of re-decoding "
                         "video every epoch -- built once, reused across "
                         "seeds and dimensions at this --frames value; trades "
                         "per-epoch temporal jitter for that reuse")
    ap.add_argument("--cache-dir", default="results/eager/frame_cache")
    ap.add_argument("--multitask", action="store_true",
                    help="train all four dimensions as four ordinal heads on "
                         "one shared encoder. They label the same clips, so "
                         "this is ~4x less compute than four separate runs and "
                         "yields the single model the served system wants. "
                         "Forces --dimension all")
    ap.add_argument("--face-crop", action="store_true",
                    help="crop each clip to its face box before caching (see "
                         "eager/face_crop.py). The face is 4.8%% of a DAiSEE "
                         "frame, so the uncropped path renders it ~49x49 px "
                         "inside a 224x224 tensor; requires --cache and writes "
                         "a separate cache directory")
    ap.add_argument("--ordinal", action="store_true", default=True)
    ap.add_argument("--no-ordinal", dest="ordinal", action="store_false")
    ap.add_argument("--class-weighted", action="store_true", default=False,
                    help="optimises balanced performance; lowers raw accuracy, "
                         "which is what published DAiSEE numbers report")
    ap.add_argument("--subject-val", action="store_true",
                    help="hold out whole subjects from Train for selection")
    ap.add_argument("--pool-train-val", action="store_true",
                    help="train on Train+Validation (+27%% clips) and take the "
                         "final epoch. There is then no held-out set, so "
                         "--epochs must have been fixed beforehand by a "
                         "separate run; see scripts/run_schedule_sweep.sh")
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    args = ap.parse_args()

    # Checked before training, not after: the baseline, full-scale and
    # face-pretrained runs are all Engagement and all default to the same --out,
    # so without this the third run silently destroys the first two -- and only
    # once the GPU hours are already spent.
    if Path(args.out).exists() and not args.overwrite:
        raise SystemExit(
            f"{args.out} already exists. Pass a distinct --out for each run "
            f"(the comparison table needs all of them), or --overwrite to replace it."
        )

    if args.multitask:
        # _clip_items switches to the 4-vector label on this sentinel; setting it
        # here rather than asking the caller keeps the two flags from disagreeing.
        args.dimension = "all"

    if args.pool_train_val and args.subject_val:
        raise SystemExit(
            "--pool-train-val and --subject-val are mutually exclusive: the "
            "first trains on everything and selects nothing, the second exists "
            "to carve out something to select on.")

    if torch.cuda.is_available():
        # Input shapes are fixed for a whole run, so cuDNN's autotuner pays for
        # itself in the first epoch. TF32 is Ampere's fast path for the conv and
        # matmul kernels; it costs mantissa bits that AMP is already spending
        # anyway, and this file has run under AMP since the first GPU results.
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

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

    runs = [run_seed(args, s, device)
            for s in range(args.seed_offset, args.seed_offset + args.seeds)]

    if args.multitask:
        # One row per dimension, each shaped like a single-task summary so the
        # comparison table can read multi-task and single-task runs the same way.
        per_dim = {}
        for d in DIMENSIONS:
            a = np.array([r["test"]["per_dimension"][d]["accuracy"] for r in runs])
            q = np.array([r["test"]["per_dimension"][d]["qwk"] for r in runs])
            v = np.array([r["validation"]["per_dimension"][d]["accuracy"]
                          for r in runs])
            tm = runs[0]["test"]["per_dimension"][d]["majority_accuracy"]
            vm = runs[0]["validation"]["per_dimension"][d]["majority_accuracy"]
            per_dim[d] = {
                "test_accuracy_mean": float(a.mean()),
                "test_accuracy_std": float(a.std()),
                "test_qwk_mean": float(q.mean()),
                "test_qwk_std": float(q.std()),
                "majority_accuracy": tm,
                "validation_accuracy_mean": float(v.mean()),
                "validation_majority_accuracy": vm,
                "test_margin_over_majority": float(a.mean() - tm),
                "validation_margin_over_majority": float(v.mean() - vm),
            }
        summary = {
            "dimension": "all (multi-task)",
            "selection_metric": "mean_qwk_on_validation",
            "config": {k: v for k, v in vars(args).items()},
            "runs": runs,
            "per_dimension": per_dim,
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)
        print()
        for d, m in per_dim.items():
            print(f"{d:12s} test acc {m['test_accuracy_mean']*100:5.2f}% "
                  f"(majority {m['majority_accuracy']*100:5.2f}%, "
                  f"margin {m['test_margin_over_majority']*100:+5.2f}) "
                  f"QWK {m['test_qwk_mean']:+.3f} "
                  f"+/- {m['test_qwk_std']:.3f}")
        print(f"wrote {args.out}")
        return

    accs = np.array([r["test"]["accuracy"] for r in runs])
    qwks = np.array([r["test"]["qwk"] for r in runs])

    # Validation and Test have materially different class balance (on Engagement,
    # 56.9% vs 49.4% majority), so raw val-vs-test accuracies are not comparable
    # and their difference reads as a generalisation gap when much of it is split
    # composition. Report each against its own baseline.
    pooled = runs[0]["validation"] is None
    val_accs = (np.array([float("nan")]) if pooled
                else np.array([r["validation"]["accuracy"] for r in runs]))
    te_maj = runs[0]["test"]["majority_accuracy"]
    va_maj = None if pooled else runs[0]["validation"]["majority_accuracy"]

    summary = {
        "dimension": args.dimension,
        "config": {k: v for k, v in vars(args).items()},
        "runs": runs,
        "test_accuracy_mean": float(accs.mean()),
        "test_accuracy_std": float(accs.std()),
        "test_qwk_mean": float(qwks.mean()),
        "test_qwk_std": float(qwks.std()),
        "majority_accuracy": te_maj,
        # null rather than a number when pooled: Validation was trained on, so
        # any score on it is a training-fit figure and would be read as a
        # held-out one sitting in this field.
        "validation_accuracy_mean": None if pooled else float(val_accs.mean()),
        "validation_majority_accuracy": va_maj,
        "test_margin_over_majority": float(accs.mean() - te_maj),
        "validation_margin_over_majority":
            None if pooled else float(val_accs.mean() - va_maj),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{args.dimension}: test accuracy "
          f"{accs.mean()*100:.2f}% +/- {accs.std()*100:.2f} "
          f"(majority {te_maj*100:.2f}%), "
          f"QWK {qwks.mean():+.3f} +/- {qwks.std():.3f}")
    if pooled:
        print(f"  margin over majority: test {(accs.mean()-te_maj)*100:+.2f} pts "
              f"(pooled Train+Validation, final epoch, no selection)")
    else:
        print(f"  margin over majority: "
              f"test {(accs.mean()-te_maj)*100:+.2f} pts, "
              f"val {(val_accs.mean()-va_maj)*100:+.2f} pts "
              f"(compare these, not raw val vs test)")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
