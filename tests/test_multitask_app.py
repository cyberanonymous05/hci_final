import pytest
from fastapi.testclient import TestClient
from server.multitask_app import app

DAISEE_TRAIN = "data/raw/daisee/DataSet/Train"

def test_health():
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}

def test_ws_black_frame_unknown():
    import base64, cv2, numpy as np
    client = TestClient(app)
    black = np.zeros((64, 64, 3), np.uint8)
    ok, buf = cv2.imencode(".jpg", black)
    b64 = base64.b64encode(buf).decode()
    with client.websocket_connect("/ws") as ws:
        ws.send_text(b64)
        msg = ws.receive_json()
    assert msg["state"] == "unknown"
    assert msg["dimensions"].keys() == {"Engagement", "Boredom", "Confusion", "Frustration"}
    assert msg["explanation"] == []

def test_ws_real_face_frame_has_explanation():
    """Needs the raw DAiSEE videos, which are license-restricted and not
    redistributed with this repository -- skipped rather than failed when absent
    so the suite stays green on a fresh clone."""
    import base64, cv2
    from eager.daisee_ingest import _index_videos
    from pathlib import Path
    if not Path(DAISEE_TRAIN).is_dir():
        pytest.skip(f"raw DAiSEE videos not present at {DAISEE_TRAIN}")
    videos = _index_videos(Path(DAISEE_TRAIN))
    if not videos:
        pytest.skip(f"no DAiSEE videos indexed under {DAISEE_TRAIN}")
    vpath = next(iter(videos.values()))
    cap = cv2.VideoCapture(str(vpath))
    ok, frame = cap.read()
    cap.release()
    assert ok
    ok, buf = cv2.imencode(".jpg", frame)
    b64 = base64.b64encode(buf).decode()

    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        ws.send_text(b64)
        msg = ws.receive_json()
    assert msg["leading_dimension"] in {"Engagement", "Boredom", "Confusion", "Frustration"}
    assert 0.0 <= msg["confidence"] <= 1.0
    assert len(msg["explanation"]) == 3
    for e in msg["explanation"]:
        assert set(e.keys()) == {"feature", "value", "shap"}
