import torch
from eager.model import EagerModel

def test_forward_full_dict():
    dims = {"face": 52, "gaze": 2, "typing": 4}
    m = EagerModel(dims, d_model=32, K=4)
    windows = {k: torch.randn(3, 16, d) for k, d in dims.items()}
    out = m(windows)
    assert out["prob"].shape == (3, 4)
    assert torch.allclose(out["prob"].sum(dim=1), torch.ones(3), atol=1e-5)
    assert out["confidence"].shape == (3,)
    assert set(out["attribution"].keys()) == set(dims.keys())
    # attribution across modalities sums to 1 per sample
    stacked = torch.stack([out["attribution"][k] for k in dims], dim=1)
    assert torch.allclose(stacked.sum(dim=1), torch.ones(3), atol=1e-5)
