"""New live server for the rewired per-dimension adaptive pipeline. Kept separate
from server/app.py (the original FER2013-emotion-head deployment, still exercised
by tests/test_app.py + tests/test_infer.py) rather than replacing it in place.
"""
import base64
from collections import deque

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket

from model.config import load_config
from model.landmark_features import extract_face_features
from server.multitask_infer import FEATURE_NAMES, MultiTaskInferencer

cfg = load_config()
_inferencer = MultiTaskInferencer(gate_tau=0.6)

app = FastAPI()


@app.get("/health")
def health():
    return {"status": "ok"}


def _decode(b64: str):
    raw = base64.b64decode(b64)
    arr = np.frombuffer(raw, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _flatten(feat: dict) -> np.ndarray:
    return np.concatenate([
        feat["blendshapes"],
        np.array([feat["ear"], feat["mar"], feat["yaw"], feat["pitch"], feat["roll"]], dtype=np.float32),
    ]).astype(np.float32)


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    buf = deque(maxlen=cfg["window"])
    try:
        while True:
            b64 = await sock.receive_text()
            frame = _decode(b64)
            feat = extract_face_features(frame) if frame is not None else None
            if feat is None:
                await sock.send_json(_inferencer.infer(np.zeros((0, len(FEATURE_NAMES)), np.float32)))
                continue
            buf.append(_flatten(feat))
            window = np.stack(buf)
            await sock.send_json(_inferencer.infer(window))
    except Exception:
        return
