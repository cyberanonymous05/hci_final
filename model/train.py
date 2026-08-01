import argparse, os
import numpy as np
import torch
from torch.utils.data import DataLoader
from model.config import load_config
from model.dataset import WindowDataset
from model.transformer import AffectTransformer

def train_emotion(features, labels, cfg, epochs=5):
    torch.manual_seed(cfg["seed"])
    ds = WindowDataset(features, labels, cfg["window"])
    dl = DataLoader(ds, batch_size=32, shuffle=True)
    m = AffectTransformer(**{k: cfg["model"][k] for k in
        ["d_model", "n_heads", "n_layers"]}, n_emotions=cfg["model"]["n_emotions"])
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
    m.train()
    for _ in range(epochs):
        for x, y in dl:
            opt.zero_grad()
            loss = loss_fn(m(x)["emotion"], y)
            loss.backward()
            opt.step()
    return m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["emotion"], default="emotion")
    ap.add_argument("--epochs", type=int, default=5)
    args = ap.parse_args()
    cfg = load_config()
    data = np.load(os.path.join(cfg["paths"]["results_dir"], "fer2013_features.npz"))
    m = train_emotion(data["features"], data["labels"], cfg, args.epochs)
    ckpt = os.path.join(cfg["paths"]["results_dir"], "checkpoints")
    os.makedirs(ckpt, exist_ok=True)
    torch.save(m.state_dict(), os.path.join(ckpt, "emotion.pt"))

if __name__ == "__main__":
    main()
