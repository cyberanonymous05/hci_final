"""New live server for the rewired per-dimension adaptive pipeline. Kept separate
from server/app.py (the original FER2013-emotion-head deployment, still exercised
by tests/test_app.py + tests/test_infer.py) rather than replacing it in place.
"""
import base64
import json
import os
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from fastapi import Body, FastAPI, HTTPException, WebSocket
from fastapi.staticfiles import StaticFiles

from model.config import load_config
from model.landmark_features import extract_face_features
from ar.derive_state import ADAPTING_DIMENSIONS
from server.deep_infer import DEEP_DIMENSIONS, DeepDimensionInferencer
from server.multitask_infer import FEATURE_NAMES, MultiTaskInferencer

cfg = load_config()
_inferencer = MultiTaskInferencer(gate_tau=0.6)

# One deep model shared across sockets: it is read-only after construction and
# loading a 50 MB checkpoint per connection would make every study session pay
# for it. The rolling frame buffer is per-connection, below.
_deep_template = DeepDimensionInferencer()

app = FastAPI()


@app.get("/health")
def health():
    return {
        "status": "ok",
        # Which estimator serves which dimension, so a session can be recorded
        # with the configuration it actually ran under rather than an assumed one.
        "deep_arm": _deep_template.available,
        "deep_dimensions": list(DEEP_DIMENSIONS) if _deep_template.available else [],
        "deep_thresholds": _deep_template.thresholds if _deep_template.available else {},
        "adapting_dimensions": _adapting(),
    }


# Hands a yoked trace from one participant's Adaptive session to the next
# participant's Yoked session across *different machines*: for a remote,
# multi-device study, browser localStorage (the original single-laptop
# mechanism, still used as a same-machine fallback in yokedTrace.ts) cannot do
# this, since each participant's browser is a separate origin on a separate
# device. FIFO, in-memory, and small (a session run is on the order of tens
# of participants) -- also appended to disk as a best-effort backup, since the
# in-memory queue is lost on a process restart.
_TRACE_QUEUE: list[dict] = []
_TRACE_LOG = Path("results/study_traces.jsonl")


@app.post("/trace")
async def submit_trace(trace: dict = Body(...)):
    _TRACE_QUEUE.append(trace)
    try:
        _TRACE_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(_TRACE_LOG, "a") as f:
            f.write(json.dumps({"stored_at": time.time(), **trace}) + "\n")
    except Exception:
        pass
    return {"queued": len(_TRACE_QUEUE)}


@app.get("/trace/next")
def next_trace():
    if not _TRACE_QUEUE:
        raise HTTPException(status_code=404, detail="no trace available yet")
    return _TRACE_QUEUE.pop(0)


def _adapting() -> list[str]:
    """Dimensions permitted to select an adaptation.

    Confusion and Frustration are excluded on the blendshape models (ROC-AUC
    0.510 / 0.528, at chance) but clear the same bar on the deep model
    (0.687 / 0.741), so the driver list depends on which arm is actually loaded
    rather than being a constant.
    """
    dims = list(ADAPTING_DIMENSIONS)
    if _deep_template.available:
        dims = sorted(set(dims) | set(DEEP_DIMENSIONS))
    return dims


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
    # Per-connection frame buffer; the model itself is shared.
    deep = DeepDimensionInferencer() if _deep_template.available else None
    adapting = _adapting()
    try:
        while True:
            b64 = await sock.receive_text()
            frame = _decode(b64)
            if deep is not None:
                deep.push(frame)
            feat = extract_face_features(frame) if frame is not None else None
            if feat is None:
                await sock.send_json(_inferencer.infer(
                    np.zeros((0, len(FEATURE_NAMES)), np.float32)))
                continue
            buf.append(_flatten(feat))
            window = np.stack(buf)
            # None until the 32-frame window fills (~3.2 s at 10 fps); until then
            # the blendshape estimates stand alone and Confusion/Frustration
            # cannot drive anything, which is the correct behaviour rather than a
            # gap to paper over.
            deep_probs = deep.predict() if deep is not None else None
            await sock.send_json(_inferencer.infer(
                window, deep_probs=deep_probs,
                deep_thresholds=deep.thresholds if deep is not None else None,
                adapting=adapting if deep_probs else ADAPTING_DIMENSIONS))
    except Exception:
        return


# Serves the built study frontend from this same process/origin/port, so a
# remote deploy is one process behind one URL -- no CORS, no second host to
# stand up, and participants get a wss:// (not ws://) socket for free because
# it inherits whatever TLS terminates in front of this port. Registered last:
# routes above take priority over the "/" mount, and this stays a no-op for
# local dev (`npm run dev` serves the frontend separately; web/dist won't
# exist yet) and for the test suite, which never builds the frontend.
_DIST = os.path.join(os.path.dirname(os.path.dirname(__file__)), "web", "dist")
if os.path.isdir(_DIST):
    app.mount("/", StaticFiles(directory=_DIST, html=True), name="frontend")
