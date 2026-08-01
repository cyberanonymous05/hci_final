import numpy as np
from model.features import extract_blendshapes, BLENDSHAPE_DIM

def test_no_face_returns_none():
    black = np.zeros((64, 64, 3), dtype=np.uint8)
    assert extract_blendshapes(black) is None

def test_dim_constant():
    assert BLENDSHAPE_DIM == 52
