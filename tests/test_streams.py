import numpy as np
from eager.streams import make_sample, windows_to_tensors

def test_make_sample_all_modalities():
    rng = np.random.default_rng(0)
    face = np.random.rand(16, 52).astype(np.float32)
    s = make_sample(face, "confused", 16, rng)
    assert set(s) == {"face", "gaze", "blink", "headpose", "typing", "mouse", "scroll"}
    assert s["gaze"].shape == (16, 2)
    assert s["blink"].shape == (16, 1)
    assert s["headpose"].shape == (16, 3)
    assert s["typing"].shape == (16, 4)
    assert s["mouse"].shape == (16, 5)
    assert s["scroll"].shape == (16, 4)

def test_windows_to_tensors_batch_dim():
    rng = np.random.default_rng(1)
    face = np.random.rand(16, 52).astype(np.float32)
    t = windows_to_tensors(make_sample(face, "engaged", 16, rng))
    assert t["face"].shape == (1, 16, 52)
    assert t["mouse"].shape == (1, 16, 5)
