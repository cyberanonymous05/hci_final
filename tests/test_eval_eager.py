import torch
from eager.daisee import synth_face_dataset
from eager.train_eager import build_batch, train_eager
from eager.eval_eager import evaluate, robustness_shift
from model.config import load_config

def test_evaluate_keys():
    cfg = load_config()
    X, y = synth_face_dataset(n_per_state=6, T=16, seed=0)
    windows, yt = build_batch(X, y, T=16, seed=0)
    model = train_eager(windows, yt, cfg, epochs=3)
    res = evaluate(model, windows, yt, K=4)
    assert set(res) == {"accuracy", "macro_f1", "ece", "brier"}
    assert 0.0 <= res["accuracy"] <= 1.0

def test_robustness_attribution_drops_when_modality_zeroed():
    cfg = load_config()
    X, y = synth_face_dataset(n_per_state=6, T=16, seed=0)
    windows, yt = build_batch(X, y, T=16, seed=0)
    model = train_eager(windows, yt, cfg, epochs=3)
    r = robustness_shift(model, windows, yt, "face")
    assert r["noised_attr"] <= r["clean_attr"] + 1e-6
