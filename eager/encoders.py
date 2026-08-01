import torch
import torch.nn as nn

class EvidentialEncoder(nn.Module):
    def __init__(self, in_dim, d_model, K):
        super().__init__()
        # Input LayerNorm: without it, low-variance near-zero modalities (e.g. a
        # single blendshape channel) leave the trunk's first ReLU layer starved of
        # gradient signal and training stalls at the class-prior prediction
        # regardless of loss function or learning rate -- verified on real DAiSEE
        # features, which are far more low-scale/skewed than the synthetic generator's
        # engineered per-class mean shifts.
        self.norm = nn.LayerNorm(in_dim)
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, d_model), nn.ReLU(),
            nn.Linear(d_model, d_model), nn.ReLU(),
        )
        self.evidence_head = nn.Linear(d_model, K)
        self.softplus = nn.Softplus()

    def forward(self, x):
        pooled = self.norm(x.mean(dim=1))  # [B, in_dim]
        h = self.trunk(pooled)            # [B, d_model]
        evidence = self.softplus(self.evidence_head(h))  # [B, K] >= 0
        return h, evidence

def build_encoders(feat_dims, d_model, K):
    return nn.ModuleDict({
        m: EvidentialEncoder(d, d_model, K) for m, d in feat_dims.items()
    })
