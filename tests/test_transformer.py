import torch
from model.transformer import AffectTransformer

def test_forward_shapes():
    m = AffectTransformer(d_model=64, n_heads=4, n_layers=2, n_emotions=7)
    x = torch.randn(3, 16, 52)
    out = m(x)
    assert out["emotion"].shape == (3, 7)
    assert out["va"].shape == (3, 2)
    assert out["va"].abs().max() <= 1.0

def test_window_one():
    m = AffectTransformer(d_model=64, n_heads=4, n_layers=2, n_emotions=7)
    out = m(torch.randn(2, 1, 52))
    assert out["emotion"].shape == (2, 7)
