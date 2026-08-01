import numpy as np
from eager.calibrate import ece, brier, fit_temperature, apply_temperature

def test_ece_perfect_is_low():
    # confident and correct -> low ECE
    probs = np.array([[0.99, 0.01], [0.01, 0.99]] * 50)
    labels = np.array([0, 1] * 50)
    assert ece(probs, labels, n_bins=5) < 0.1

def test_brier_zero_when_perfect():
    probs = np.array([[1.0, 0.0], [0.0, 1.0]])
    labels = np.array([0, 1])
    assert brier(probs, labels, K=2) < 1e-6

def test_temperature_positive():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(100, 4)) * 3
    labels = logits.argmax(axis=1)
    T = fit_temperature(logits, labels)
    assert T > 0
    p = apply_temperature(logits, T)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-5)
