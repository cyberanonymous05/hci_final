import numpy as np
import pandas as pd

DAISEE_STATES = ["engaged", "bored", "confused", "frustrated"]
# DAiSEE csv columns -> our state
_COL_TO_STATE = {"Engagement": "engaged", "Boredom": "bored",
                 "Confusion": "confused", "Frustration": "frustrated"}
_COLS = ["Boredom", "Engagement", "Confusion", "Frustration"]

def parse_labels(csv_path):
    df = pd.read_csv(csv_path)
    # Real DAiSEE CSVs ship headers with trailing spaces ("Frustration "); normalise.
    df.columns = [c.strip() for c in df.columns]
    rows = []
    for _, r in df.iterrows():
        vals = {c: r[c] for c in _COLS}
        top_col = max(vals, key=vals.get)
        rows.append((str(r["ClipID"]).strip(), DAISEE_STATES.index(_COL_TO_STATE[top_col])))
    return rows

def synth_face_dataset(n_per_state, T, seed):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for s in range(4):
        base = rng.normal(0.3 + 0.1 * s, 0.05, size=(52,))   # per-state mean shift
        for _ in range(n_per_state):
            w = base[None, :] + rng.normal(0.0, 0.05, size=(T, 52))
            X.append(np.clip(w, 0.0, 1.0).astype(np.float32)); y.append(s)
    return np.stack(X), np.array(y, dtype=np.int64)
