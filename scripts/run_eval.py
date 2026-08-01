# scripts/run_eval.py
import json, os
import numpy as np
import torch
from model.config import load_config
from data.fer2013 import load_fer2013
from model.dataset import images_to_features
from model.transformer import AffectTransformer
from model.eval import evaluate_emotion

def main():
    cfg = load_config()
    csv = os.path.join(cfg["paths"]["fer2013_dir"], "fer2013.csv")
    images, labels, usage = load_fer2013(csv)
    mask = usage == "PublicTest"
    feats, kept = images_to_features(images[mask])
    y = labels[mask][kept]
    m = AffectTransformer(**{k: cfg["model"][k] for k in
        ["d_model", "n_heads", "n_layers"]}, n_emotions=cfg["model"]["n_emotions"])
    ckpt = os.path.join(cfg["paths"]["results_dir"], "checkpoints", "emotion.pt")
    m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    res = evaluate_emotion(m, feats, y, cfg)
    out = os.path.join(cfg["paths"]["results_dir"], "emotion_eval.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"accuracy={res['accuracy']:.3f} macro_f1={res['macro_f1']:.3f}")

if __name__ == "__main__":
    main()
