"""FER2013 CSV loader.

FER2013 ships as a single CSV: an integer `emotion` label, a space-separated
`pixels` string of 2304 greyscale values (48x48, row-major), and a `Usage`
column splitting Training / PublicTest / PrivateTest.

This is the basic-emotion path, kept separate from the DAiSEE affect-dimension
path (eager/daisee.py) that produces the paper's reported results.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Canonical FER2013 label order -- index matches the CSV's `emotion` column.
EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

IMAGE_SIDE = 48
_N_PIXELS = IMAGE_SIDE * IMAGE_SIDE


def load_fer2013(csv_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (images [N, 48, 48] uint8, labels [N] int, usage [N] str).

    Rows whose `pixels` field does not hold exactly 2304 values are dropped --
    truncated rows appear in some redistributed copies of the dataset.
    """
    df = pd.read_csv(csv_path)
    missing = {"emotion", "pixels", "Usage"} - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing FER2013 column(s): {sorted(missing)}")

    rows = [np.fromstring(p, dtype=np.uint8, sep=" ") for p in df["pixels"]]
    keep = np.array([r.size == _N_PIXELS for r in rows])

    images = np.stack([rows[i] for i in np.flatnonzero(keep)])
    images = images.reshape(-1, IMAGE_SIDE, IMAGE_SIDE)
    labels = df["emotion"].to_numpy()[keep].astype(int)
    usage = df["Usage"].to_numpy()[keep].astype(str)
    return images, labels, usage
