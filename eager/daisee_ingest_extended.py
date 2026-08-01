"""Extended real DAiSEE ingestion: adds raw 468(+iris)-point Face Mesh landmarks and
derived dynamics (EAR/MAR/head-pose) alongside the existing 52-dim blendshapes.

Mirrors eager.daisee_ingest.build_split's clip-sampling logic exactly (same T evenly
spaced frames, same pad-forward-on-missing-face handling) so results are directly
comparable; the only difference is model.landmark_features.extract_face_features
instead of model.features.extract_blendshapes for the per-frame call.

Per-frame feature layout (single flat vector, so it drops into the same [N,T,D]
caching/consumption code as the blendshapes-only path):
  [0:52]     blendshapes
  [52:1486]  landmarks_norm, flattened (478 points * 3)
  [1486]     ear
  [1487]     mar
  [1488]     yaw
  [1489]     pitch
  [1490]     roll
"""
from __future__ import annotations

import os
from multiprocessing import get_context
from pathlib import Path
from typing import Any
import time

import numpy as np

from eager.daisee import parse_labels
from eager.daisee_ingest import VIDEO_EXTS, _index_videos

FEAT_DIM = 52 + 478 * 3 + 5  # 1491


def _flatten(feat: dict) -> np.ndarray:
    return np.concatenate([
        feat["blendshapes"],
        feat["landmarks_norm"].reshape(-1),
        np.array([feat["ear"], feat["mar"], feat["yaw"], feat["pitch"], feat["roll"]], dtype=np.float32),
    ]).astype(np.float32)


def clip_to_window_extended(video_path: Path, T: int) -> np.ndarray | None:
    import cv2
    from model.landmark_features import extract_face_features

    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if total <= 0:
        cap.release()
        return None
    idxs = np.linspace(0, total - 1, num=T, dtype=int)
    want = set(int(i) for i in idxs)

    feats: list[np.ndarray] = []
    i = 0
    ok, frame = cap.read()
    while ok:
        if i in want:
            f = extract_face_features(frame)
            if f is not None:
                feats.append(_flatten(f))
        i += 1
        ok, frame = cap.read()
    cap.release()

    if not feats:
        return None
    while len(feats) < T:
        feats.append(feats[-1])
    return np.stack(feats[:T]).astype(np.float32)


def _worker(args: tuple[str, int]) -> np.ndarray | None:
    vpath_str, T = args
    return clip_to_window_extended(Path(vpath_str), T)


def build_split_extended(
    daisee_dir: str | Path, split: str = "Train", T: int = 16, limit: int | None = None,
    n_workers: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """n_workers>1 parallelizes across clips (each worker gets its own MediaPipe
    landmarker instance, lazily created on first use -- process-isolated, so this is
    safe). CPU-bound (video decode + per-frame landmark/pose math), so this scales
    close to linearly with core count."""
    daisee_dir = Path(daisee_dir)
    labels_csv = daisee_dir / "Labels" / f"{split}Labels.csv"
    if not labels_csv.exists():
        raise FileNotFoundError(f"missing {labels_csv}")
    split_root = daisee_dir / "DataSet" / split
    if not split_root.exists():
        split_root = daisee_dir

    rows = parse_labels(labels_csv)
    if limit is not None:
        rows = rows[:limit]
    index = _index_videos(split_root)

    valid_rows = []
    dropped_no_video = 0
    for clip_id, label in rows:
        stem = Path(clip_id).stem
        vpath = index.get(stem) or index.get(clip_id)
        if vpath is None:
            dropped_no_video += 1
            continue
        valid_rows.append((str(vpath), label))

    t0 = time.perf_counter()
    if n_workers is None:
        n_workers = max(1, (os.cpu_count() or 1) - 1)

    if n_workers <= 1:
        windows = [clip_to_window_extended(Path(v), T) for v, _ in valid_rows]
    else:
        ctx = get_context("spawn")
        with ctx.Pool(processes=n_workers) as pool:
            windows = pool.map(_worker, [(v, T) for v, _ in valid_rows], chunksize=4)

    X: list[np.ndarray] = []
    y: list[int] = []
    dropped_no_face = 0
    for (_, label), w in zip(valid_rows, windows):
        if w is None:
            dropped_no_face += 1
            continue
        X.append(w)
        y.append(label)

    report = {
        "split": split, "clips_requested": len(rows), "clips_used": len(X),
        "dropped_no_video": dropped_no_video, "dropped_no_face": dropped_no_face,
        "seconds": round(time.perf_counter() - t0, 2), "feat_dim": FEAT_DIM,
        "n_workers": n_workers,
    }
    if not X:
        return np.empty((0, T, FEAT_DIM), np.float32), np.empty((0,), np.int64), report
    return np.stack(X).astype(np.float32), np.asarray(y, dtype=np.int64), report
