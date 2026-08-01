# server/app.py
import base64, os
import cv2
import numpy as np
import torch
from collections import deque
from fastapi import FastAPI, WebSocket
from model.config import load_config
from model.transformer import AffectTransformer
from model.features import extract_blendshapes
from server.infer import AffectInferencer

cfg = load_config()
_model = AffectTransformer(**{k: cfg["model"][k] for k in
    ["d_model", "n_heads", "n_layers"]}, n_emotions=cfg["model"]["n_emotions"])
_ckpt = os.path.join(cfg["paths"]["results_dir"], "checkpoints", "emotion.pt")
if os.path.exists(_ckpt):
    _model.load_state_dict(torch.load(_ckpt, map_location="cpu"))
_inferencer = AffectInferencer(_model, cfg)

app = FastAPI()

@app.get("/health")
def health():
    return {"status": "ok"}

def _decode(b64: str):
    raw = base64.b64decode(b64)
    arr = np.frombuffer(raw, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)

@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    buf = deque(maxlen=cfg["window"])
    try:
        while True:
            b64 = await sock.receive_text()
            frame = _decode(b64)
            feat = extract_blendshapes(frame) if frame is not None else None
            if feat is None:
                await sock.send_json(_inferencer.infer(np.zeros((0, 52), np.float32)))
                continue
            buf.append(feat)
            window = np.stack(buf)
            await sock.send_json(_inferencer.infer(window))
    except Exception:
        return
