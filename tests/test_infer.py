import numpy as np
from server.infer import AffectInferencer
from model.transformer import AffectTransformer
from model.config import load_config

def test_infer_schema():
    cfg = load_config()
    inf = AffectInferencer(AffectTransformer(64, 4, 2, 7), cfg)
    out = inf.infer(np.random.rand(cfg["window"], 52).astype(np.float32))
    assert set(out) == {"state", "valence", "arousal", "confidence", "latency_ms"}
    assert out["state"] in {"boredom", "frustration", "focus"}

def test_infer_empty_is_unknown():
    cfg = load_config()
    inf = AffectInferencer(AffectTransformer(64, 4, 2, 7), cfg)
    out = inf.infer(np.zeros((0, 52), np.float32))
    assert out["state"] == "unknown"
