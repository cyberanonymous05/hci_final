import time
import numpy as np
import torch
from model.mapper import map_valence_arousal, map_emotion
from data.fer2013 import EMOTIONS

class AffectInferencer:
    def __init__(self, model, cfg):
        self.model = model.eval()
        self.cfg = cfg

    def infer(self, features_window):
        t0 = time.perf_counter()
        if features_window is None or len(features_window) == 0:
            return {"state": "unknown", "valence": 0.0, "arousal": 0.0,
                    "confidence": 0.0, "latency_ms": 0.0}
        x = torch.from_numpy(features_window.astype(np.float32)).unsqueeze(0)
        with torch.no_grad():
            out = self.model(x)
        va = out["va"][0].tolist()
        conf = float(torch.softmax(out["emotion"][0], dim=0).max())
        # FER2013-only deployment: state from trained emotion head. Switches to map_valence_arousal(va) once the Aff-Wild2 V-A branch (Task 16) is trained.
        emotion_idx = int(out["emotion"][0].argmax())
        state = map_emotion(EMOTIONS[emotion_idx])
        return {"state": state, "valence": va[0], "arousal": va[1],
                "confidence": conf,
                "latency_ms": (time.perf_counter() - t0) * 1000}
