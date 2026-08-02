"""Extract ResNet-18 embeddings for all three DAiSEE splits and cache them.

Parallel across clips: the dominant cost is video decode rather than the forward
pass, so worker processes scale this close to linearly. Each worker builds its
own encoder once and reuses it for every clip it handles.

    python -m eager.run_deep_features --workers 6
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from eager.daisee import parse_labels
from eager.daisee_ingest import _index_videos
from eager.deep_features import EMBED_DIM, embed_clip, load_encoder

CACHE_PATH = "results/eager/deep_feature_cache.npz"

_MODEL = None


def _worker(args):
    """One clip. The encoder is process-global so it is built once per worker."""
    global _MODEL
    if _MODEL is None:
        _MODEL = load_encoder()
    vpath, T, size = args
    if vpath is None:
        return None
    try:
        return embed_clip(vpath, _MODEL, T=T, size=size)
    except Exception:
        return None


def embed_split_parallel(daisee_dir: Path, split: str, T: int, size: int,
                         workers: int) -> tuple[np.ndarray, dict]:
    rows = parse_labels(daisee_dir / "Labels" / f"{split}Labels.csv")
    index = _index_videos(daisee_dir / "DataSet" / split)
    paths = [
        str(index[Path(c).stem]) if Path(c).stem in index
        else (str(index[c]) if c in index else None)
        for c, _ in rows
    ]

    t0 = time.perf_counter()
    ctx = get_context("spawn")
    with ctx.Pool(processes=workers) as pool:
        embeddings = pool.map(_worker, [(p, T, size) for p in paths], chunksize=8)

    dropped = 0
    out = []
    for e in embeddings:
        if e is None:
            dropped += 1
            # Zero-fill rather than drop, so row order still matches the label file.
            e = np.zeros((T, EMBED_DIM), dtype=np.float32)
        out.append(e)

    X = np.stack(out).astype(np.float32)
    report = {
        "split": split, "clips": len(rows), "dropped": dropped,
        "frames_per_clip": T, "embed_dim": EMBED_DIM, "image_size": size,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    return X, report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--daisee-dir", default="data/raw/daisee")
    ap.add_argument("--out", default=CACHE_PATH)
    ap.add_argument("--frames-per-clip", type=int, default=16)
    ap.add_argument("--image-size", type=int, default=160)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    daisee_dir = Path(args.daisee_dir)
    cache, reports = {}, []
    for split, key in [("Train", "tr"), ("Validation", "va"), ("Test", "te")]:
        X, rep = embed_split_parallel(
            daisee_dir, split, args.frames_per_clip, args.image_size, args.workers)
        print(f"{split}: {X.shape} dropped={rep['dropped']} {rep['seconds']}s", flush=True)
        cache[f"X{key}"] = X
        reports.append(rep)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, provenance=json.dumps(reports), **cache)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
