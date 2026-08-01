import numpy as np
import torch
from model.dataset import WindowDataset

def test_window_dataset_shapes():
    feats = np.random.rand(10, 52).astype(np.float32)
    labels = np.arange(10)
    ds = WindowDataset(feats, labels, window=4)
    x, y = ds[0]
    assert x.shape == (4, 52)
    assert isinstance(y.item(), int) or y.dtype == torch.int64
    assert len(ds) == 10
