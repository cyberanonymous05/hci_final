import numpy as np
from server.eager_infer import EagerInferencer
from eager.model import EagerModel
from model.config import load_config

def _model(cfg):
    ec = cfg["eager"]
    return EagerModel(ec["feat_dims"], ec["d_model"], len(ec["states"]))

def test_infer_schema():
    cfg = load_config()
    inf = EagerInferencer(_model(cfg), cfg)
    T = cfg["eager"]["window"]
    windows = {m: np.random.rand(T, d).astype(np.float32)
               for m, d in cfg["eager"]["feat_dims"].items()}
    out = inf.infer(windows)
    assert set(out) == {"state", "confidence", "gate", "attribution", "per_modality_u", "latency_ms"}
    assert out["state"] in cfg["eager"]["states"]
    assert out["gate"] in {"apply", "defer"}
    assert set(out["attribution"].keys()) == set(cfg["eager"]["modalities"])

def test_infer_none_is_unknown_defer():
    cfg = load_config()
    inf = EagerInferencer(_model(cfg), cfg)
    out = inf.infer(None)
    assert out["state"] == "unknown"
    assert out["gate"] == "defer"
