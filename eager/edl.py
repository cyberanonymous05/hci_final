import torch

def to_alpha(evidence):
    return evidence + 1.0

def dirichlet_strength(alpha):
    return alpha.sum(dim=1, keepdim=True)

def predictive_prob(alpha):
    return alpha / dirichlet_strength(alpha)

def uncertainty(alpha, K):
    return K / dirichlet_strength(alpha)

def _kl_dirichlet_uniform(alpha, K):
    # KL(Dir(alpha) || Dir(1)) closed form
    S = alpha.sum(dim=1, keepdim=True)
    t1 = torch.lgamma(S) - torch.lgamma(alpha).sum(dim=1, keepdim=True)
    t2 = -(torch.lgamma(torch.tensor(float(K)))) + 0.0  # lgamma(K*1)=lgamma(K); Dir(1) term
    t3 = ((alpha - 1.0) * (torch.digamma(alpha) - torch.digamma(S))).sum(dim=1, keepdim=True)
    return (t1 + t2 + t3).squeeze(1)

def edl_loss(evidence, target_onehot, K, kl_weight):
    alpha = to_alpha(evidence)
    S = dirichlet_strength(alpha)
    # expected cross-entropy under Dirichlet: sum tgt * (digamma(S) - digamma(alpha))
    ece = (target_onehot * (torch.digamma(S) - torch.digamma(alpha))).sum(dim=1)
    alpha_tilde = target_onehot + (1.0 - target_onehot) * alpha
    kl = _kl_dirichlet_uniform(alpha_tilde, K)
    return (ece + kl_weight * kl).mean()
