"""Ingestion-logic tests that do NOT need the real DAiSEE download.

They drive clip_to_window with a fake extractor and a synthetic video written to a temp
file, and build_split against a tiny hand-made Labels CSV + fake videos. The MediaPipe
extraction itself is covered by SP1's feature tests; here we test the sampling, pad, and
label-matching logic that turns clips into training windows.
"""

import numpy as np
import pytest

from eager.daisee import parse_labels
from eager.daisee_ingest import build_split, clip_to_window

cv2 = pytest.importorskip("cv2")


def test_parse_labels_tolerates_real_daisee_header(tmp_path):
    # The real DAiSEE CSVs ship headers with trailing spaces ("Frustration ") and
    # ClipIDs carrying the .avi extension. parse_labels must normalise both.
    csv = tmp_path / "TrainLabels.csv"
    csv.write_text(
        "ClipID,Boredom,Engagement,Confusion,Frustration \n"
        "1100011002.avi,0,2,0,0\n"      # engaged (idx 0)
        "1100052051.avi,0,0,0,3\n"      # frustrated (idx 3)
    )
    rows = parse_labels(csv)
    assert rows == [("1100011002.avi", 0), ("1100052051.avi", 3)]


def _write_dummy_video(path, frames=30, h=64, w=64):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(path), fourcc, 30.0, (w, h))
    rng = np.random.default_rng(0)
    for _ in range(frames):
        vw.write((rng.random((h, w, 3)) * 255).astype(np.uint8))
    vw.release()


def test_clip_to_window_samples_T_frames(tmp_path):
    vid = tmp_path / "c1.mp4"
    _write_dummy_video(vid, frames=40)
    # Fake extractor: every frame yields a valid 52-vector.
    win = clip_to_window(vid, T=16, extract_fn=lambda f: np.ones(52, np.float32))
    assert win is not None
    assert win.shape == (16, 52)


def test_clip_to_window_pads_forward_when_faces_sparse(tmp_path):
    vid = tmp_path / "c2.mp4"
    _write_dummy_video(vid, frames=40)
    calls = {"n": 0}

    def flaky(_frame):
        calls["n"] += 1
        return np.full(52, 0.5, np.float32) if calls["n"] <= 3 else None

    win = clip_to_window(vid, T=16, extract_fn=flaky)
    assert win is not None
    assert win.shape == (16, 52)          # padded forward to stable T
    assert np.allclose(win[-1], 0.5)      # last valid frame repeated


def test_clip_to_window_none_when_no_face(tmp_path):
    vid = tmp_path / "c3.mp4"
    _write_dummy_video(vid, frames=20)
    assert clip_to_window(vid, T=16, extract_fn=lambda f: None) is None


def test_build_split_matches_labels_to_videos(tmp_path):
    (tmp_path / "Labels").mkdir()
    (tmp_path / "DataSet" / "Train" / "u1").mkdir(parents=True)
    csv = tmp_path / "Labels" / "TrainLabels.csv"
    csv.write_text(
        "ClipID,Boredom,Engagement,Confusion,Frustration\n"
        "clipA.avi,0,3,0,0\n"      # engaged
        "clipB.avi,3,0,0,0\n"      # bored
    )
    for name in ("clipA", "clipB"):
        _write_dummy_video(tmp_path / "DataSet" / "Train" / "u1" / f"{name}.mp4")

    X, y, report = build_split(
        tmp_path, "Train", T=8, extract_fn=lambda f: np.ones(52, np.float32)
    )
    assert X.shape == (2, 8, 52)
    assert set(y.tolist()) == {0, 1}       # engaged + bored
    assert report["clips_used"] == 2
    assert report["dropped_no_video"] == 0


def test_build_split_reports_missing_video(tmp_path):
    (tmp_path / "Labels").mkdir()
    (tmp_path / "DataSet" / "Train").mkdir(parents=True)
    (tmp_path / "Labels" / "TrainLabels.csv").write_text(
        "ClipID,Boredom,Engagement,Confusion,Frustration\nghost.avi,0,3,0,0\n"
    )
    X, y, report = build_split(
        tmp_path, "Train", T=8, extract_fn=lambda f: np.ones(52, np.float32)
    )
    assert X.shape[0] == 0
    assert report["dropped_no_video"] == 1
