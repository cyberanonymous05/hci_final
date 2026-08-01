import torch
from sklearn.metrics import confusion_matrix
from model.dataset import WindowDataset
from model.metrics import accuracy, macro_f1

def evaluate_emotion(model, features, labels, cfg):
    ds = WindowDataset(features, labels, cfg["window"])
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(len(ds)):
            x, _ = ds[i]
            logits = model(x.unsqueeze(0))["emotion"]
            preds.append(int(logits.argmax(dim=1).item()))
    cm = confusion_matrix(labels, preds, labels=list(range(7)))
    return {
        "accuracy": accuracy(labels, preds),
        "macro_f1": macro_f1(labels, preds),
        "confusion": cm.tolist(),
    }
