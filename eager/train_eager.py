import numpy as np
import torch
from eager.model import EagerModel
from eager.edl import edl_loss
from eager.streams import make_sample
from model.config import load_config

def build_batch(X_face, y, T, seed):
    rng = np.random.default_rng(seed)
    states = ["engaged", "bored", "confused", "frustrated"]
    per_mod = None
    for i in range(len(X_face)):
        s = make_sample(X_face[i], states[int(y[i])], T, rng)
        if per_mod is None:
            per_mod = {m: [] for m in s}          # modalities defined by the sample
        for m in per_mod:
            per_mod[m].append(s[m])
    windows = {m: torch.from_numpy(np.stack(v).astype(np.float32)) for m, v in per_mod.items()}
    return windows, torch.from_numpy(np.asarray(y, dtype=np.int64))

def train_eager(windows, y, cfg, epochs=20):
    ec = cfg["eager"]
    torch.manual_seed(cfg["seed"])
    K = len(ec["states"])
    feat_dims = ec["feat_dims"]
    model = EagerModel(feat_dims, ec["d_model"], K)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)  # EDL needs a higher lr to escape the slow-start plateau
    onehot = torch.eye(K)[y]
    model.train()
    for epoch in range(epochs):
        klw = min(1.0, epoch / max(1, ec["kl_anneal_epochs"]))
        opt.zero_grad()
        out = model(windows)
        loss = edl_loss(out["fused_evidence"], onehot, K, kl_weight=klw)
        # deep supervision on each modality's evidence
        ds = sum(edl_loss(out["per_modality_evidence"][m], onehot, K, kl_weight=klw)
                 for m in model.modalities) / len(model.modalities)
        loss = loss + ec["deep_sup_beta"] * ds
        loss.backward()
        opt.step()
    return model
