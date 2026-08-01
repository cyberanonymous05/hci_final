import torch
from eager.edl import to_alpha, dirichlet_strength, predictive_prob, uncertainty, edl_loss

def test_alpha_and_strength():
    ev = torch.zeros(2, 4)                 # no evidence
    a = to_alpha(ev)
    assert torch.allclose(a, torch.ones(2, 4))
    assert torch.allclose(dirichlet_strength(a), torch.full((2, 1), 4.0))

def test_uncertainty_max_when_no_evidence():
    a = to_alpha(torch.zeros(3, 4))
    u = uncertainty(a, K=4)
    assert torch.allclose(u, torch.ones(3, 1))     # K/S = 4/4 = 1

def test_predictive_prob_sums_to_one():
    a = to_alpha(torch.rand(5, 4) * 10)
    p = predictive_prob(a)
    assert torch.allclose(p.sum(dim=1), torch.ones(5), atol=1e-5)

def test_edl_loss_nonneg_and_lower_for_correct():
    K = 4
    tgt = torch.tensor([[1.0, 0, 0, 0]])
    good = torch.tensor([[20.0, 0, 0, 0]])         # strong right evidence
    bad = torch.tensor([[0.0, 20.0, 0, 0]])        # strong wrong evidence
    lg = edl_loss(good, tgt, K, kl_weight=0.0)
    lb = edl_loss(bad, tgt, K, kl_weight=0.0)
    assert lg.item() >= 0.0
    assert lg.item() < lb.item()
