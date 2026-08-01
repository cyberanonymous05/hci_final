from fastapi.testclient import TestClient
from server.multitask_app import app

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
    import base64, cv2
    from eager.daisee_ingest import _index_videos
    from pathlib import Path
    videos = _index_videos(Path("data/raw/daisee/DataSet/Train"))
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
