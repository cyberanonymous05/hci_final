import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from model.features import extract_blendshapes

def images_to_features(images):
    feats, kept = [], []
    for i, img in enumerate(images):
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        v = extract_blendshapes(img)
        if v is not None:
            feats.append(v)
            kept.append(i)
    if not feats:
        return np.zeros((0, 52), np.float32), np.array([], int)
    return np.stack(feats), np.array(kept, int)

class WindowDataset(Dataset):
    def __init__(self, features, labels, window):
        self.features = features.astype(np.float32)
        self.labels = labels
        self.window = window

    def __len__(self):
        return len(self.features)

    def __getitem__(self, i):
        start = max(0, i - self.window + 1)
        chunk = self.features[start:i + 1]
        if len(chunk) < self.window:
            pad = np.repeat(chunk[:1], self.window - len(chunk), axis=0)
            chunk = np.concatenate([pad, chunk], axis=0)
        x = torch.from_numpy(chunk)
        y = torch.tensor(int(self.labels[i]), dtype=torch.int64)
        return x, y
