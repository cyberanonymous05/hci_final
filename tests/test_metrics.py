import numpy as np
from model.metrics import accuracy, macro_f1, ccc, rmse

def test_accuracy_perfect():
    assert accuracy([0, 1, 2], [0, 1, 2]) == 1.0

def test_ccc_identical_is_one():
    y = np.array([0.1, 0.5, -0.3, 0.9])
    assert abs(ccc(y, y) - 1.0) < 1e-6

def test_rmse_zero():
    assert rmse([1.0, 2.0], [1.0, 2.0]) == 0.0

def test_macro_f1_range():
    f = macro_f1([0, 1, 1], [0, 1, 0])
    assert 0.0 <= f <= 1.0
