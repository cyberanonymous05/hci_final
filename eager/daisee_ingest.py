"""Real DAiSEE ingestion: video clips -> per-frame MediaPipe blendshapes -> windows.

DAiSEE (https://people.iith.ac.in/vineethnb/resources/daisee/) ships ~9k short clips
labelled for Engagement / Boredom / Confusion / Frustration. This module turns a clip
into the same [T, 52] blendshape window the synthetic path produces, so real face data
plugs straight into `build_batch` / `train_eager` with no downstream change.

Behavioural modalities (typing/mouse/scroll) stay synthetic and label-conditioned:
no public dataset aligns them with facial affect. That is the declared limitation, not
an accident of this pipeline.

Layout expected (Kaggle mirror `olgaparfenova/daisee` or the official release):

    data/raw/daisee/
      Labels/{Train,Validation,Test}Labels.csv   # ClipID + 4 affect columns
      DataSet/{Train,Validation,Test}/<user>/<clip>/<ClipID>.avi   # or .mp4

`build_split` is tolerant about the exact directory nesting: it indexes every video
under the split root by filename stem and matches on ClipID.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from eager.daisee import DAISEE_STATES, parse_labels

VIDEO_EXTS = (".avi", ".mp4", ".mov", ".mkv")


def _index_videos(split_root: Path) -> dict[str, Path]:
    """Map ClipID stem -> video path for every video under the split root."""
    index: dict[str, Path] = {}
    for ext in VIDEO_EXTS:
        for p in split_root.rglob(f"*{ext}"):
            index.setdefault(p.stem, p)
    return index


def clip_to_window(video_path: Path, T: int, extract_fn=None) -> np.ndarray | None:
    """Sample T frames evenly across a clip and extract 52-D blendshapes each.

    Returns [T, 52] float32, or None if no face was detected on enough frames.
    Frames with no detected face are dropped; if fewer than T remain the last valid
    frame is repeated (pad-forward) so the window shape is stable.
    """
    import cv2  # local import: only needed when real video is actually ingested

    if extract_fn is None:
        from model.features import extract_blendshapes as extract_fn

    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if total <= 0:
        cap.release()
        return None
    # Evenly spaced frame indices across the clip.
    idxs = np.linspace(0, total - 1, num=T, dtype=int)
    want = set(int(i) for i in idxs)

    feats: list[np.ndarray] = []
    i = 0
    ok, frame = cap.read()
    while ok:
        if i in want:
            bs = extract_fn(frame)
            if bs is not None:
                feats.append(bs.astype(np.float32))
        i += 1
        ok, frame = cap.read()
    cap.release()

    if not feats:
        return None
    while len(feats) < T:
        feats.append(feats[-1])          # pad-forward to a stable T
    return np.stack(feats[:T]).astype(np.float32)


def build_split(
    daisee_dir: str | Path,
    split: str = "Train",
    T: int = 16,
    limit: int | None = None,
    extract_fn=None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build (X[N,T,52], y[N]) from a real DAiSEE split.

    `limit` caps the number of clips (useful for a fast smoke run). Returns a report
    dict recording how many clips were requested, decoded, and dropped for no face —
    numbers the paper should state rather than hide.
    """
    daisee_dir = Path(daisee_dir)
    labels_csv = daisee_dir / "Labels" / f"{split}Labels.csv"
    if not labels_csv.exists():
        raise FileNotFoundError(
            f"missing {labels_csv}. Expected DAiSEE Labels/{split}Labels.csv. "
            f"Download the dataset first (see eager/daisee_ingest docstring)."
        )
    split_root = daisee_dir / "DataSet" / split
    if not split_root.exists():
        split_root = daisee_dir  # fall back to a flat layout

    rows = parse_labels(labels_csv)
    if limit is not None:
        rows = rows[:limit]
    index = _index_videos(split_root)

    X: list[np.ndarray] = []
    y: list[int] = []
    dropped_no_video = 0
    dropped_no_face = 0
    t0 = time.perf_counter()
    for clip_id, label in rows:
        stem = Path(clip_id).stem
        vpath = index.get(stem) or index.get(clip_id)
        if vpath is None:
            dropped_no_video += 1
            continue
        w = clip_to_window(vpath, T, extract_fn=extract_fn)
        if w is None:
            dropped_no_face += 1
            continue
        X.append(w)
        y.append(label)

    report = {
        "split": split,
        "clips_requested": len(rows),
        "clips_used": len(X),
        "dropped_no_video": dropped_no_video,
        "dropped_no_face": dropped_no_face,
        "seconds": round(time.perf_counter() - t0, 2),
        "states": DAISEE_STATES,
    }
    if not X:
        return np.empty((0, T, 52), np.float32), np.empty((0,), np.int64), report
    return np.stack(X).astype(np.float32), np.asarray(y, dtype=np.int64), report
