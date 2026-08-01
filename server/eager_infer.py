import time
import numpy as np
import torch
from eager.gate import gate_decision

class EagerInferencer:
    def __init__(self, model, cfg):
        self.model = model.eval()
        self.cfg = cfg
        self.ec = cfg["eager"]

    def infer(self, windows):
        t0 = time.perf_counter()
        mods = self.ec["modalities"]
        if windows is None or any(m not in windows or windows[m] is None for m in mods):
            return {"state": "unknown", "confidence": 0.0, "gate": "defer",
                    "attribution": {m: 0.0 for m in mods},
                    "per_modality_u": {m: 1.0 for m in mods}, "latency_ms": 0.0}
        tin = {m: torch.from_numpy(windows[m].astype(np.float32)).unsqueeze(0) for m in mods}
        with torch.no_grad():
            out = self.model(tin)
        conf = float(out["confidence"][0])
        idx = int(out["prob"][0].argmax())
        state = self.ec["states"][idx]
        return {
            "state": state, "confidence": conf,
            "gate": gate_decision(conf, self.ec["tau"]),
            "attribution": {m: float(out["attribution"][m][0]) for m in mods},
            "per_modality_u": {m: float(out["per_modality_u"][m][0]) for m in mods},
            "latency_ms": (time.perf_counter() - t0) * 1000,
        }
