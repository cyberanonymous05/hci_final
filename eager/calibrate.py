import numpy as np

def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def ece(probs, labels, n_bins=10):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    e = 0.0
    N = len(labels)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        acc = correct[mask].mean()
        avg_conf = conf[mask].mean()
        e += (mask.sum() / N) * abs(acc - avg_conf)
    return float(e)

def brier(probs, labels, K):
    onehot = np.eye(K)[labels]
    return float(((probs - onehot) ** 2).sum(axis=1).mean())

def apply_temperature(logits, T):
    return _softmax(logits / T)

def fit_temperature(logits, labels):
    """Select T by negative log-likelihood (Guo et al., 2017).

    Note that NLL is not ECE. On severely imbalanced targets the NLL-optimal T
    lands well above 1, flattening probabilities until the model is
    under-confident and ECE *rises* -- measured on all four DAiSEE dimensions in
    eager/calibration_analysis.py. Prefer fit_temperature_ece when the reported
    quantity is calibration error.
    """
    best_T, best_nll = 1.0, np.inf
    for T in np.linspace(0.05, 5.0, 100):
        p = apply_temperature(logits, T)
        nll = -np.log(p[np.arange(len(labels)), labels] + 1e-12).mean()
        if nll < best_nll:
            best_nll, best_T = nll, float(T)
    return best_T

def fit_temperature_ece(logits, labels, n_bins=10, lo=0.05, hi=5.0, n=199):
    """Select T by expected calibration error on the held-out split.

    Optimises the quantity actually reported. Ties are broken toward T=1 so that
    calibration is only applied when it demonstrably helps.
    """
    best_T, best_e = 1.0, np.inf
    for T in np.linspace(lo, hi, n):
        e = ece(apply_temperature(logits, float(T)), labels, n_bins=n_bins)
        if e < best_e - 1e-12 or (abs(e - best_e) <= 1e-12 and abs(T - 1.0) < abs(best_T - 1.0)):
            best_e, best_T = e, float(T)
    return best_T
