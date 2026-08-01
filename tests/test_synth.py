import numpy as np
from eager.synth import gen_typing, gen_mouse, gen_scroll, gen_behavior, STATE_INDEX

def test_shapes():
    rng = np.random.default_rng(0)
    assert gen_typing("engaged", 16, rng).shape == (16, 4)
    assert gen_mouse("frustrated", 16, rng).shape == (16, 5)
    assert gen_scroll("confused", 16, rng).shape == (16, 4)
    b = gen_behavior("bored", 16, rng)
    assert set(b) == {"typing", "mouse", "scroll"}

def test_confused_more_scroll_reversals_than_bored():
    # col 1 = scroll reversals; re-reading (confused) should exceed skimming (bored)
    con = np.mean([gen_scroll("confused", 32, np.random.default_rng(s))[:, 1].mean() for s in range(20)])
    bor = np.mean([gen_scroll("bored", 32, np.random.default_rng(s))[:, 1].mean() for s in range(20)])
    assert con > bor

def test_frustrated_slower_typing_than_engaged():
    # col 0 = inter-key interval; frustrated mean should exceed engaged mean
    eng = np.mean([gen_typing("engaged", 32, np.random.default_rng(s))[:, 0].mean() for s in range(20)])
    fru = np.mean([gen_typing("frustrated", 32, np.random.default_rng(s))[:, 0].mean() for s in range(20)])
    assert fru > eng

def test_frustrated_more_reversals_than_engaged():
    eng = np.mean([gen_mouse("engaged", 32, np.random.default_rng(s))[:, 2].mean() for s in range(20)])
    fru = np.mean([gen_mouse("frustrated", 32, np.random.default_rng(s))[:, 2].mean() for s in range(20)])
    assert fru > eng

def test_deterministic():
    a = gen_typing("confused", 16, np.random.default_rng(7))
    b = gen_typing("confused", 16, np.random.default_rng(7))
    assert np.allclose(a, b)
