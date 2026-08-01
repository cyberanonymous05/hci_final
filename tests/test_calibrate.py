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


def test_fit_temperature_ece_beats_nll_fit_on_imbalanced_data():
    """The reason fit_temperature_ece exists: on a heavily imbalanced, mildly
    overconfident problem, the NLL-optimal temperature overshoots and leaves the
    model under-confident, so ECE-selected T should calibrate at least as well."""
    import numpy as np
    from eager.calibrate import apply_temperature, ece, fit_temperature, fit_temperature_ece

    rng = np.random.default_rng(0)
    n = 3000
    # Overconfident and weakly discriminative -- the regime the DAiSEE models are
    # actually in, where NLL and ECE disagree about the right temperature.
    y = (rng.random(n) < 0.08).astype(int)
    p1 = np.clip(0.08 + 0.25 * y + rng.normal(0, 0.05, n), 0.001, 0.999)
    p1 = np.clip(p1 ** 0.35, 0.001, 0.999)          # push probabilities toward 1
    logits = np.log(np.column_stack([1 - p1, p1]) + 1e-12)

    T_nll = fit_temperature(logits, y)
    T_ece = fit_temperature_ece(logits, y)
    assert ece(apply_temperature(logits, T_ece), y) <= ece(apply_temperature(logits, T_nll), y)


def test_fit_temperature_ece_returns_near_one_when_already_calibrated():
    """No spurious rescaling of a model that is already well calibrated."""
    import numpy as np
    from eager.calibrate import fit_temperature_ece

    rng = np.random.default_rng(1)
    p1 = rng.uniform(0.05, 0.95, 4000)
    y = (rng.random(4000) < p1).astype(int)          # perfectly calibrated by construction
    logits = np.log(np.column_stack([1 - p1, p1]) + 1e-12)
    assert 0.8 <= fit_temperature_ece(logits, y) <= 1.25
