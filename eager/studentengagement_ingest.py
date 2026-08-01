"""Student-Engagement-Dataset ingestion for cross-dataset validation.

An openly downloadable (Kaggle: joyee19/studentengagement) still-image dataset of
2,120 webcam-style frames organised as folder-per-class:

    Engaged/{engaged, confused, frustrated}
    Not engaged/{bored, drowsy, Looking Away}

Used strictly as a held-out test set for models trained on DAiSEE. Nothing here
trains anything, and no image from this dataset is ever fitted on.

Three of DAiSEE's four dimensions have a defensible mapping onto these folders,
declared in DIMENSION_MAPPINGS below and fixed before any result was computed.
Engagement, Confusion and Frustration are evaluated; Boredom is not, because
"bored" and "drowsy" here name a coarser construct than DAiSEE's boredom
intensity scale and any binarisation would be arbitrary.

Two differences from DAiSEE are unavoidable and are reported alongside results
rather than hidden:

  * These are single frames, not 10-second clips. Temporal aggregations
    (std/min/max/frame-delta) are undefined, so only the mean-pooled 57-dim
    feature set transfers. A model selected under a temporal aggregation cannot
    be evaluated here.
  * The class taxonomy is not DAiSEE's ordinal intensity scale. A frame labelled
    "engaged" asserts a category, not a level, so agreement is necessarily
    coarser than DAiSEE's own Test split.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

# Folder -> binary target, per DAiSEE dimension. Declared before evaluation.
# A value of None means the folder carries no evidence about that dimension and
# its images are excluded from that dimension's evaluation entirely -- guessing
# a label would manufacture agreement or disagreement that the data cannot
# support.
DIMENSION_MAPPINGS: dict[str, dict[str, int | None]] = {
    "Engagement": {
        "engaged": 1,
        "confused": 1,        # confusion is an engaged state in this taxonomy
        "frustrated": 1,
        "bored": 0,
        "drowsy": 0,
        "looking away": 0,
    },
    "Confusion": {
        "confused": 1,
        "engaged": 0,
        "frustrated": None,   # frustration and confusion co-occur; not disjoint
        "bored": 0,
        "drowsy": 0,
        "looking away": None, # face often not frontal; no confusion evidence
    },
    "Frustration": {
        "frustrated": 1,
        "engaged": 0,
        "confused": None,     # see above
        "bored": 0,
        "drowsy": 0,
        "looking away": None,
    },
}

EVALUABLE_DIMENSIONS = tuple(DIMENSION_MAPPINGS)


def index_images(root: str | Path) -> list[tuple[Path, str]]:
    """Return [(path, class_folder_name_lowercased)] for every image found."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"missing dataset root {root}")
    out = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            out.append((p, p.parent.name.strip().lower()))
    if not out:
        raise FileNotFoundError(f"no images with extensions {IMAGE_EXTS} under {root}")
    return out


def labels_for(classes: list[str], dimension: str) -> np.ndarray:
    """Binary targets for one dimension; NaN marks images to exclude."""
    if dimension not in DIMENSION_MAPPINGS:
        raise ValueError(
            f"{dimension!r} has no declared mapping "
            f"(evaluable: {list(EVALUABLE_DIMENSIONS)})"
        )
    mapping = DIMENSION_MAPPINGS[dimension]
    unknown = sorted({c for c in classes if c not in mapping})
    if unknown:
        raise ValueError(f"unmapped class folder(s) for {dimension}: {unknown}")
    return np.array(
        [np.nan if mapping[c] is None else float(mapping[c]) for c in classes],
        dtype=float,
    )


def extract_features(
    root: str | Path, limit: int | None = None
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Extract the 57-dim mean-pooled feature vector per image.

    Layout matches eager/per_dimension_eval: 52 blendshapes followed by
    EAR/MAR/yaw/pitch/roll. A single frame is its own mean, so this is directly
    comparable to the DAiSEE mean aggregation.
    """
    import cv2
    from model.landmark_features import extract_face_features

    items = index_images(root)
    if limit is not None:
        items = items[:limit]

    feats: list[np.ndarray] = []
    kept: list[str] = []
    dropped_unreadable = 0
    dropped_no_face = 0
    t0 = time.perf_counter()

    for path, cls in items:
        img = cv2.imread(str(path))
        if img is None:
            dropped_unreadable += 1
            continue
        f = extract_face_features(img)
        if f is None:
            dropped_no_face += 1
            continue
        feats.append(
            np.concatenate([
                f["blendshapes"],
                np.array([f["ear"], f["mar"], f["yaw"], f["pitch"], f["roll"]],
                         dtype=np.float32),
            ]).astype(np.float32)
        )
        kept.append(cls)

    if not feats:
        raise RuntimeError(f"no usable images extracted from {root}")

    X = np.stack(feats)
    provenance = {
        "source": "kaggle:joyee19/studentengagement",
        "root": str(root),
        "images_found": len(items),
        "images_used": int(len(X)),
        "dropped_unreadable": dropped_unreadable,
        "dropped_no_face": dropped_no_face,
        "feature_dim": int(X.shape[1]),
        "class_counts": {c: kept.count(c) for c in sorted(set(kept))},
        "seconds": round(time.perf_counter() - t0, 2),
    }
    return X, kept, provenance
