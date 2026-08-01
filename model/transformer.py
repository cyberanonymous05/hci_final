import torch
import torch.nn as nn
from model.features import BLENDSHAPE_DIM

class AffectTransformer(nn.Module):
    def __init__(self, d_model=64, n_heads=4, n_layers=2, n_emotions=7):
        super().__init__()
        self.proj = nn.Linear(BLENDSHAPE_DIM, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.emotion_head = nn.Linear(d_model, n_emotions)
        self.va_head = nn.Linear(d_model, 2)

    def forward(self, x):
        h = self.encoder(self.proj(x))   # [B, T, d]
        pooled = h.mean(dim=1)           # [B, d]
        return {
            "emotion": self.emotion_head(pooled),
            "va": torch.tanh(self.va_head(pooled)),
        }
