import numpy as np

STATE_INDEX = {"engaged": 0, "bored": 1, "confused": 2, "frustrated": 3}

# literature-grounded per-state multipliers (base means modulated by state)
# [interval, backspace, burstiness, dwell]
_TYPING = {
    "engaged":    [0.18, 0.02, 0.8, 0.09],
    "bored":      [0.30, 0.03, 0.4, 0.12],
    "confused":   [0.40, 0.08, 0.5, 0.14],
    "frustrated": [0.45, 0.12, 0.6, 0.15],
}
# [speed, curvature, reversals, idle, clickrate]
_MOUSE = {
    "engaged":    [1.0, 0.10, 0.5, 0.10, 0.30],
    "bored":      [0.6, 0.15, 0.8, 0.35, 0.10],
    "confused":   [0.7, 0.30, 1.5, 0.20, 0.20],
    "frustrated": [1.2, 0.40, 2.5, 0.10, 0.45],
}
# [speed, reversals, dwell, jerk] — engaged reads steadily; bored scrolls fast and
# aimlessly; confused re-reads (many up/down reversals, long dwell); frustrated is fast
# and jerky. Literature-grounded direction, declared synthetic.
_SCROLL = {
    "engaged":    [0.8, 0.3, 0.25, 0.10],
    "bored":      [1.5, 0.6, 0.08, 0.20],
    "confused":   [0.5, 1.8, 0.35, 0.15],
    "frustrated": [1.7, 1.2, 0.06, 0.50],
}

def _emit(mean_vec, T, rng, noise=0.1):
    mean = np.asarray(mean_vec, dtype=np.float64)
    out = mean[None, :] + rng.normal(0.0, noise, size=(T, mean.shape[0])) * mean[None, :]
    return np.clip(out, 0.0, None).astype(np.float32)

def gen_typing(state, T, rng):
    return _emit(_TYPING[state], T, rng)

def gen_mouse(state, T, rng):
    return _emit(_MOUSE[state], T, rng)

def gen_scroll(state, T, rng):
    return _emit(_SCROLL[state], T, rng)

def gen_behavior(state, T, rng):
    return {"typing": gen_typing(state, T, rng), "mouse": gen_mouse(state, T, rng),
            "scroll": gen_scroll(state, T, rng)}
