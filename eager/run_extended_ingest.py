"""One-shot: ingest all three real DAiSEE splits with the extended feature extractor
(blendshapes + 478-point landmarks + EAR/MAR/head-pose) and cache to disk.
"""
import time
import numpy as np

from model.config import load_config
from eager.daisee_ingest_extended import build_split_extended

CACHE_PATH = "results/eager/real_face_cache_extended.npz"


def main():
    cfg = load_config()
    T = cfg["eager"]["window"]
    daisee_dir = cfg["eager"]["paths"]["daisee_dir"]

    out = {}
    for split, key in [("Train", "tr"), ("Validation", "va"), ("Test", "te")]:
        t0 = time.time()
        X, y, report = build_split_extended(daisee_dir, split, T=T, n_workers=10)
        print(f"{split}: {report} elapsed={time.time()-t0:.1f}s")
        out[f"X{key}"] = X
        out[f"y{key}"] = y

    np.savez_compressed(CACHE_PATH, **out)
    print(f"wrote {CACHE_PATH}")


if __name__ == "__main__":
    main()
