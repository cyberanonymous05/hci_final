# scripts/preprocess_fer2013.py
import os
import numpy as np
from model.config import load_config
from data.fer2013 import load_fer2013
from model.dataset import images_to_features

def main():
    cfg = load_config()
    csv = os.path.join(cfg["paths"]["fer2013_dir"], "fer2013.csv")
    images, labels, usage = load_fer2013(csv)
    mask = usage == "Training"
    feats, kept = images_to_features(images[mask])
    kept_labels = labels[mask][kept]
    os.makedirs(cfg["paths"]["results_dir"], exist_ok=True)
    out = os.path.join(cfg["paths"]["results_dir"], "fer2013_features.npz")
    np.savez(out, features=feats, labels=kept_labels)
    print(f"saved {len(feats)} feature rows to {out}")

if __name__ == "__main__":
    main()
