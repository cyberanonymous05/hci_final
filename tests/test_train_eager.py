import torch
from eager.daisee import synth_face_dataset
from eager.train_eager import build_batch, train_eager
from model.config import load_config

def test_build_batch_shapes():
    X, y = synth_face_dataset(n_per_state=3, T=16, seed=0)
    windows, yt = build_batch(X, y, T=16, seed=0)
    assert windows["face"].shape == (12, 16, 52)
    assert windows["mouse"].shape == (12, 16, 5)
    assert windows["scroll"].shape == (12, 16, 4)
    assert yt.shape == (12,)

def test_train_eager_smoke_and_learns():
    cfg = load_config()
    X, y = synth_face_dataset(n_per_state=8, T=16, seed=0)
    windows, yt = build_batch(X, y, T=16, seed=0)
    model = train_eager(windows, yt, cfg, epochs=5)
    with torch.no_grad():
        out = model(windows)
    acc = (out["prob"].argmax(dim=1) == yt).float().mean().item()
    assert acc > 0.4      # better than chance (0.25) on separable synthetic data
