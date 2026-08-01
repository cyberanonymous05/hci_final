import numpy as np
from model.eval import evaluate_emotion
from model.transformer import AffectTransformer
from model.config import load_config

def test_evaluate_emotion_keys():
    cfg = load_config()
    m = AffectTransformer(64, 4, 2, 7)
    feats = np.random.rand(20, 52).astype(np.float32)
    labels = np.random.randint(0, 7, 20)
    res = evaluate_emotion(m, feats, labels, cfg)
    assert set(res) == {"accuracy", "macro_f1", "confusion"}
    assert len(res["confusion"]) == 7
