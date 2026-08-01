import numpy as np

def _ablate(windows, drop):
    out = {}
    for k, v in windows.items():
        out[k] = np.zeros_like(v) if k in drop else v
    return out

def _ranked(attribution):
    return [m for m, _ in sorted(attribution.items(), key=lambda kv: kv[1], reverse=True)]

def comprehensiveness(predict_fn, windows, attribution, top_k):
    _, base = predict_fn(windows)
    drop = set(_ranked(attribution)[:top_k])
    _, ablated = predict_fn(_ablate(windows, drop))
    return float(base - ablated)

def sufficiency(predict_fn, windows, attribution, top_k):
    _, base = predict_fn(windows)
    keep = set(_ranked(attribution)[:top_k])
    drop = set(attribution) - keep
    _, only_top = predict_fn(_ablate(windows, drop))
    # retained fraction of the original predicted prob
    return float(only_top / (base + 1e-9))

def deletion_auc(predict_fn, windows, attribution):
    order = _ranked(attribution)
    probs = []
    dropped = set()
    _, p = predict_fn(windows)
    probs.append(p)
    for m in order:
        dropped.add(m)
        _, p = predict_fn(_ablate(windows, dropped))
        probs.append(p)
    return float(np.trapezoid(probs, dx=1.0 / (len(probs) - 1)) if len(probs) > 1 else probs[0])
