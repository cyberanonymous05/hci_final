import numpy as np
from model.train import train_emotion
from model.config import load_config

def test_train_emotion_smoke():
    feats = np.random.rand(40, 52).astype(np.float32)
    labels = np.random.randint(0, 7, size=40)
    cfg = load_config()
    model = train_emotion(feats, labels, cfg, epochs=1)
    import torch
    out = model(torch.randn(2, cfg["window"], 52))
    assert out["emotion"].shape == (2, 7)
