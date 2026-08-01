import torch
from eager.fusion import EvidentialFusion

def test_fusion_output_shapes_and_attr_simplex():
    fus = EvidentialFusion(d_model=64, K=4, n_modalities=3)
    hs = torch.randn(5, 3, 64)
    evs = torch.rand(5, 3, 4) * 5
    out = fus(hs, evs)
    assert out["fused_evidence"].shape == (5, 4)
    assert out["attribution"].shape == (5, 3)
    assert torch.allclose(out["attribution"].sum(dim=1), torch.ones(5), atol=1e-5)
    assert (out["fused_evidence"] >= 0).all()

def test_high_uncertainty_modality_downweighted():
    torch.manual_seed(0)
    fus = EvidentialFusion(d_model=16, K=4, n_modalities=2)
    hs = torch.randn(1, 2, 16)
    # modality 0 = lots of evidence (low u); modality 1 = ~zero evidence (u->1, r->0)
    evs = torch.tensor([[[10.0, 10, 10, 10], [0.0, 0, 0, 0]]])
    out = fus(hs, evs)
    a = out["attribution"][0]
    assert a[0] > a[1]    # certain modality gets more weight

def test_max_uncertainty_modality_fully_suppressed():
    # A modality at maximum uncertainty (zero evidence -> u=1, r=0) must get
    # ~0 attribution REGARDLESS of its learned score. Force a large score on the
    # uncertain modality by making its key project strongly onto q; multiplicative
    # gating must still suppress it (additive-log gating would not).
    torch.manual_seed(0)
    fus = EvidentialFusion(d_model=8, K=4, n_modalities=3)
    hs = torch.randn(4, 3, 8) * 5.0                       # large magnitudes -> large scores
    evs = torch.rand(4, 3, 4) * 8 + 2.0                   # all confident...
    evs[:, 1, :] = 0.0                                    # ...except modality 1 (max uncertainty)
    out = fus(hs, evs)
    assert out["attribution"][:, 1].max().item() < 1e-4   # fully suppressed
    assert torch.allclose(out["attribution"].sum(dim=1), torch.ones(4), atol=1e-5)
