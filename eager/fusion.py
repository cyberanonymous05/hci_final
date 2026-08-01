import math
import torch
import torch.nn as nn
from eager.edl import to_alpha, uncertainty

class EvidentialFusion(nn.Module):
    def __init__(self, d_model, K, n_modalities):
        super().__init__()
        self.K = K
        self.d_model = d_model
        self.q = nn.Parameter(torch.randn(d_model))
        self.k_proj = nn.Linear(d_model, d_model)
        self.eps = 1e-8

    def forward(self, hs, evs):
        # hs: [B,M,d], evs: [B,M,K]
        k = self.k_proj(hs)                                   # [B,M,d]
        score = (k @ self.q) / math.sqrt(self.d_model)        # [B,M]
        alpha = to_alpha(evs)                                 # [B,M,K]
        S = alpha.sum(dim=2)                                  # [B,M]
        u = self.K / S                                        # [B,M] in (0,1]
        r = 1.0 - u                                           # reliability in [0,1)
        # Multiplicative reliability gating: content attention softmax(score) is
        # scaled by reliability r, then renormalised to the modality simplex.
        # r_m -> 0 (max uncertainty) drives a_m -> 0 EXACTLY, so an uncertain
        # modality is guaranteed suppressed regardless of its learned score. An
        # additive log(r) bias inside the softmax cannot guarantee this: a large
        # unbounded score survives the bounded log-penalty.
        w = torch.softmax(score, dim=1)                       # [B,M] content attention
        gated = r * w                                         # [B,M] reliability-weighted
        a = gated / (gated.sum(dim=1, keepdim=True) + self.eps)  # [B,M] renormalised
        fused_evidence = (a.unsqueeze(2) * evs).sum(dim=1)    # [B,K]
        return {"fused_evidence": fused_evidence, "attribution": a, "per_modality_u": u}
