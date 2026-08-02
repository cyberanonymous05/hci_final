"""Re-ingest DAiSEE at T=32 frames per clip.

The shipped cache samples 16 evenly-spaced frames from each ~10 s clip, i.e.
roughly 5% of the available frames. Engagement's selected configuration uses a
temporal standard-deviation feature, so within-clip dynamics demonstrably carry
signal; this doubles the sampling rate to test whether 16 frames was leaving
signal on the table.
"""
import time
import numpy as np
from eager.daisee_ingest_extended import build_split_extended

CACHE_PATH = "results/eager/real_face_cache_T32.npz"


def main():
    out = {}
    for split, key in [("Train", "tr"), ("Validation", "va"), ("Test", "te")]:
        t0 = time.time()
        X, y, rep = build_split_extended("data/raw/daisee", split, T=32, n_workers=6)
        print(f"{split}: used={rep['clips_used']} dropped_no_face={rep['dropped_no_face']} "
              f"{time.time()-t0:.0f}s", flush=True)
        out[f"X{key}"] = X
        out[f"y{key}"] = y
    np.savez_compressed(CACHE_PATH, **out)
    print(f"wrote {CACHE_PATH}")


if __name__ == "__main__":
    main()
