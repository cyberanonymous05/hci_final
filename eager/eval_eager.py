import numpy as np
import torch
from sklearn.metrics import f1_score
from eager.calibrate import ece, brier

def evaluate(model, windows, y, K):
    model.eval()
    with torch.no_grad():
        out = model(windows)
    probs = out["prob"].numpy()
    preds = probs.argmax(axis=1)
    yl = y.numpy()
    return {
        "accuracy": float((preds == yl).mean()),
        "macro_f1": float(f1_score(yl, preds, average="macro")),
        "ece": ece(probs, yl),
        "brier": brier(probs, yl, K),
    }

def robustness_shift(model, windows, y, modality):
    """E6: forcing a modality to maximum uncertainty must lower its attribution.

    We zero the target modality's *evidence* (not its input), driving alpha->1,
    S->K, u->1, r->0, so the uncertainty-inverse bias log(r+eps) suppresses it.
    This directly exercises EAGER's fusion mechanism and holds deterministically,
    unlike zeroing the input window (which routes through the encoder's biases and
    is out-of-distribution, so its effect on attribution is arbitrary).
    """
    model.eval()
    i = model.modalities.index(modality)
    with torch.no_grad():
        clean = model(windows)["attribution"][modality].mean().item()
        hs, evs = [], []
        for m in model.modalities:
            h, ev = model.encoders[m](windows[m])
            if m == modality:
                ev = torch.zeros_like(ev)          # force max uncertainty
            hs.append(h); evs.append(ev)
        fout = model.fusion(torch.stack(hs, dim=1), torch.stack(evs, dim=1))
        noised = fout["attribution"][:, i].mean().item()
    return {"clean_attr": clean, "noised_attr": noised}
