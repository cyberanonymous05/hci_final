import torch
import torch.nn as nn
from eager.encoders import build_encoders
from eager.fusion import EvidentialFusion
from eager.edl import to_alpha, uncertainty, predictive_prob

class EagerModel(nn.Module):
    def __init__(self, feat_dims, d_model, K):
        super().__init__()
        self.modalities = sorted(feat_dims)          # fixed order
        self.K = K
        self.encoders = build_encoders(feat_dims, d_model, K)
        self.fusion = EvidentialFusion(d_model, K, len(self.modalities))

    def forward(self, windows):
        hs, evs = [], []
        per_ev = {}
        for m in self.modalities:
            h, ev = self.encoders[m](windows[m])
            hs.append(h); evs.append(ev); per_ev[m] = ev
        hs = torch.stack(hs, dim=1)                  # [B,M,d]
        evs = torch.stack(evs, dim=1)                # [B,M,K]
        fout = self.fusion(hs, evs)
        alpha = to_alpha(fout["fused_evidence"])
        prob = predictive_prob(alpha)
        conf = (1.0 - uncertainty(alpha, self.K)).squeeze(1)   # [B]
        attribution = {m: fout["attribution"][:, i] for i, m in enumerate(self.modalities)}
        per_u = {m: fout["per_modality_u"][:, i] for i, m in enumerate(self.modalities)}
        return {"fused_evidence": fout["fused_evidence"], "prob": prob,
                "confidence": conf, "attribution": attribution,
                "per_modality_u": per_u, "per_modality_evidence": per_ev}
