from fastapi.testclient import TestClient
from server.app import app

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
