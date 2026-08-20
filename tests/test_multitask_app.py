import pytest
from fastapi.testclient import TestClient
from server.multitask_app import app

DAISEE_TRAIN = "data/raw/daisee/DataSet/Train"

def test_health_reports_which_estimator_serves_each_dimension():
    """/health carries the arm configuration, not just liveness: a study session
    must be recordable with the setup it actually ran under, and whether the deep
    checkpoint loaded changes which dimensions may drive an adaptation."""
    client = TestClient(app)
    body = client.get("/health").json()

    assert body["status"] == "ok"
    assert isinstance(body["deep_arm"], bool)
    assert "Engagement" in body["adapting_dimensions"]

    if body["deep_arm"]:
        # Confusion and Frustration are at chance on the blendshape models and
        # excluded there; the deep arm is the only reason they may drive anything.
        assert set(body["deep_dimensions"]) == {"Confusion", "Frustration"}
        assert set(body["deep_dimensions"]) <= set(body["adapting_dimensions"])
        # 0.5 would fire on ~0% of frames for a head trained on 78% single-class
        # data -- thresholds must come from the Validation-selected file.
        for d in body["deep_dimensions"]:
            assert 0.0 < body["deep_thresholds"][d] < 0.5
    else:
        assert body["deep_dimensions"] == []
        assert "Confusion" not in body["adapting_dimensions"]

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


# --- hybrid estimator: probability scales must be reconciled -----------------

def test_activation_maps_each_decision_boundary_to_one_half():
    """Regression: the UI compares one number per dimension against fixed
    thresholds (0.5-0.6). The hybrid serves Frustration from a head that decides
    at 0.20, so passing raw p_high meant condense/scaffolding fired essentially
    never while every offline metric said the model worked."""
    from server.multitask_infer import activation

    for t in (0.5, 0.33, 0.20, 0.81):
        assert activation(t, t) == pytest.approx(0.5), f"boundary {t}"
        assert activation(0.0, t) == pytest.approx(0.0)
        assert activation(1.0, t) == pytest.approx(1.0)
        # monotone, or the argmax over dimensions becomes meaningless
        vals = [activation(p / 20, t) for p in range(21)]
        assert vals == sorted(vals)

    # a calibrated dimension must be left exactly as it was
    for p in (0.0, 0.25, 0.5, 0.75, 1.0):
        assert activation(p, 0.5) == pytest.approx(p)


def test_deep_dimensions_cross_activation_at_their_own_threshold():
    """A Frustration reading just over its 0.20 boundary must clear the UI's 0.6
    condense threshold once rescaled -- that is the whole point of the field."""
    from server.multitask_infer import activation

    # just above the boundary -> just above 0.5, not yet condensing
    assert activation(0.22, 0.20) > 0.5
    assert activation(0.22, 0.20) < 0.6
    # clearly high for this head -> clears the condense threshold
    assert activation(0.60, 0.20) > 0.6
    # and a raw 0.60 would have been needed before, which this head never emits
    assert activation(0.15, 0.20) < 0.5
