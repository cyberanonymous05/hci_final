import torch
from eager.encoders import EvidentialEncoder, build_encoders

def test_encoder_shapes_and_nonneg_evidence():
    enc = EvidentialEncoder(in_dim=52, d_model=64, K=4)
    h, ev = enc(torch.randn(3, 16, 52))
    assert h.shape == (3, 64)
    assert ev.shape == (3, 4)
    assert (ev >= 0).all()

def test_build_encoders_registry():
    dims = {"face": 52, "gaze": 2, "typing": 4}
    mods = build_encoders(dims, d_model=32, K=4)
    assert set(mods.keys()) == {"face", "gaze", "typing"}
    h, ev = mods["gaze"](torch.randn(2, 16, 2))
    assert h.shape == (2, 32) and ev.shape == (2, 4)
