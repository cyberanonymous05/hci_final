"""EngageNet ingestion for cross-dataset validation.

EngageNet (Singh et al., ICMI 2023) is used here strictly as a held-out test set:
the DAiSEE-trained engagement classifier is applied to it with no fine-tuning and
no re-calibration. Nothing in this module trains anything.

Feature extraction deliberately reuses eager.daisee_ingest_extended's per-clip
windowing (same T evenly-spaced frames, same pad-forward-on-missing-face rule,
same flat 1491-dim per-frame layout) so that a DAiSEE-trained model sees features
built exactly the way its training features were built. Any deviation here would
confound "does the model generalise" with "did the feature pipeline change".

EngageNet ships four engagement classes; DAiSEE's engagement dimension is a
four-level ordinal that the paper binarises at >=2. The mapping between them is
fixed in CLASS_TO_BINARY below and must not be adjusted after seeing results.
"""
from __future__ import annotations

import os
import time
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eager.daisee_ingest import VIDEO_EXTS, _index_videos
from eager.daisee_ingest_extended import FEAT_DIM, clip_to_window_extended

# EngageNet's four annotator-assigned classes, collapsed onto the same binary
# high/low engagement target the paper reports for DAiSEE. Declared before any
# evaluation is run; see docs/dataset_access_requests.md.
CLASS_TO_BINARY = {
    "highly-engaged": 1,
    "engaged": 1,
    "barely-engaged": 0,
    "not-engaged": 0,
}

# Tolerated spellings seen in label files/papers, normalised onto the keys above.
_CLASS_ALIASES = {
    "highly engaged": "highly-engaged",
    "highlyengaged": "highly-engaged",
    "barely engaged": "barely-engaged",
    "barelyengaged": "barely-engaged",
    "not engaged": "not-engaged",
    "notengaged": "not-engaged",
    "disengaged": "not-engaged",
}


def normalize_class(raw: str) -> str:
    """Map a raw EngageNet label string onto a CLASS_TO_BINARY key."""
    k = str(raw).strip().lower().replace("_", "-")
    k = _CLASS_ALIASES.get(k, k)
    k = _CLASS_ALIASES.get(k.replace("-", " "), k)
    if k not in CLASS_TO_BINARY:
        raise ValueError(
            f"unrecognised EngageNet engagement label {raw!r} "
            f"(known: {sorted(CLASS_TO_BINARY)})"
        )
    return k


def label_to_binary(raw: str) -> int:
    """EngageNet class string -> binary high(1)/low(0) engagement."""
    return CLASS_TO_BINARY[normalize_class(raw)]


def read_labels(labels_csv: str | Path) -> pd.DataFrame:
    """Read an EngageNet split label file.

    Expects a clip identifier column and an engagement label column. Column
    naming varies between the released CSV and the baselines repo, so both are
    resolved by pattern rather than hardcoded.
    """
    df = pd.read_csv(labels_csv)
    df.columns = [c.strip() for c in df.columns]

    clip_col = _pick_column(df, ("clip", "video", "file", "name", "id"))
    label_col = _pick_column(df, ("label", "engagement", "class", "target"))
    if clip_col is None or label_col is None:
        raise ValueError(
            f"{labels_csv}: could not identify clip/label columns in {list(df.columns)}"
        )

    out = pd.DataFrame({
        "clip_id": df[clip_col].astype(str).str.strip(),
        "engagement_class": df[label_col].map(normalize_class),
    })
    out["engagement_binary"] = out["engagement_class"].map(CLASS_TO_BINARY)
    return out


def _pick_column(df: pd.DataFrame, keys: tuple[str, ...]) -> str | None:
    for c in df.columns:
        lc = c.lower()
        if any(k in lc for k in keys):
            return c
    return None


def build_split(
    engagenet_dir: str | Path,
    labels_csv: str | Path,
    video_root: str | Path | None = None,
    T: int = 16,
    limit: int | None = None,
    n_workers: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Extract [N, T, 1491] features + [N] binary engagement labels.

    Returns (X, y, provenance). Clips whose video is missing, or from which no
    frame yields a face, are dropped and counted in provenance -- the same
    accounting DAiSEE ingestion reports, so drop rates are comparable across the
    two datasets rather than silently differing.
    """
    engagenet_dir = Path(engagenet_dir)
    root = Path(video_root) if video_root is not None else engagenet_dir
    if not root.exists():
        raise FileNotFoundError(f"missing EngageNet video root {root}")

    df = read_labels(labels_csv)
    if limit is not None:
        df = df.iloc[:limit]

    index = _index_videos(root)
    if not index:
        raise FileNotFoundError(
            f"no videos with extensions {sorted(VIDEO_EXTS)} found under {root}"
        )

    valid: list[tuple[str, int]] = []
    dropped_no_video = 0
    for clip_id, y in zip(df["clip_id"], df["engagement_binary"]):
        stem = Path(clip_id).stem
        vpath = index.get(stem) or index.get(clip_id)
        if vpath is None:
            dropped_no_video += 1
            continue
        valid.append((str(vpath), int(y)))

    t0 = time.perf_counter()
    if n_workers is None:
        n_workers = max(1, (os.cpu_count() or 1) - 1)

    if n_workers <= 1:
        windows = [clip_to_window_extended(Path(v), T) for v, _ in valid]
    else:
        ctx = get_context("spawn")
        with ctx.Pool(processes=n_workers) as pool:
            windows = pool.map(_worker, [(v, T) for v, _ in valid], chunksize=4)

    X_list, y_list = [], []
    dropped_no_face = 0
    for w, (_, y) in zip(windows, valid):
        if w is None:
            dropped_no_face += 1
            continue
        X_list.append(w)
        y_list.append(y)

    if not X_list:
        raise RuntimeError(f"no usable clips extracted from {root}")

    X = np.stack(X_list).astype(np.float32)
    y = np.asarray(y_list, dtype=np.int64)
    provenance = {
        "source": "engagenet",
        "labels_csv": str(labels_csv),
        "video_root": str(root),
        "clips_requested": int(len(df)),
        "clips_used": int(len(X)),
        "dropped_no_video": dropped_no_video,
        "dropped_no_face": dropped_no_face,
        "frames_per_clip": T,
        "feature_dim": FEAT_DIM,
        "class_to_binary": CLASS_TO_BINARY,
        "seconds": round(time.perf_counter() - t0, 2),
    }
    return X, y, provenance


def _worker(args: tuple[str, int]) -> np.ndarray | None:
    vpath_str, T = args
    return clip_to_window_extended(Path(vpath_str), T)
