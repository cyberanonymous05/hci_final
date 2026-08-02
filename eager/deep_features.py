"""ImageNet-pretrained ResNet-18 embeddings from DAiSEE frames.

The gap to published DAiSEE results is a representation gap: competing methods
run deep encoders over raw pixels, while this system uses 57 hand-designed
blendshape and head-pose channels. This module tests that explanation directly by
extracting a 512-dimensional pooled ResNet-18 embedding per frame, which can then
be fed through the same evaluation harness as the blendshape features.

ResNet-18 is defined here rather than imported from torchvision, whose installed
build is incompatible with the installed torch ("operator torchvision::nms does
not exist"). The architecture is the standard one, so the cached ImageNet
checkpoint loads unchanged.

The resulting model is deliberately *not* a replacement for the shipped
classifier. A 512-dimensional embedding has no per-feature interpretation, so the
SHAP explanations that the adaptive framework depends on would become
meaningless. It is evaluated to quantify the representation gap, and the intended
deployment is hybrid: deep features for the estimate, blendshapes for the
explanation.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

CHECKPOINT = Path.home() / ".cache/torch/hub/checkpoints/resnet18-f37072fd.pth"
EMBED_DIM = 512
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def conv3x3(cin, cout, stride=1):
    return nn.Conv2d(cin, cout, 3, stride, 1, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, cin, cout, stride=1, downsample=None):
        super().__init__()
        self.conv1 = conv3x3(cin, cout, stride)
        self.bn1 = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(cout, cout)
        self.bn2 = nn.BatchNorm2d(cout)
        self.downsample = downsample

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class ResNet18(nn.Module):
    """Standard torchvision-layout ResNet-18, so the published checkpoint loads."""

    def __init__(self, num_classes: int = 1000):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = self._make_layer(64, 2)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes, 1, stride, bias=False),
                nn.BatchNorm2d(planes),
            )
        layers = [BasicBlock(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        layers += [BasicBlock(planes, planes) for _ in range(1, blocks)]
        return nn.Sequential(*layers)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Pooled 512-d penultimate features; the classifier head is unused."""
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return torch.flatten(self.avgpool(x), 1)


def load_encoder() -> ResNet18:
    if not CHECKPOINT.exists():
        raise FileNotFoundError(
            f"missing ImageNet checkpoint at {CHECKPOINT}. Fetch it with:\n"
            "  curl -L -o ~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth \\\n"
            "    https://download.pytorch.org/models/resnet18-f37072fd.pth"
        )
    model = ResNet18()
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu"))
    model.eval()
    torch.set_grad_enabled(False)
    return model


def preprocess(frames_bgr: list[np.ndarray], size: int = 160) -> torch.Tensor:
    """BGR uint8 frames -> normalised NCHW float tensor.

    160px rather than the usual 224 because this runs on CPU over ~137k frames;
    faces occupy most of a DAiSEE frame, so the resolution loss is modest.
    """
    import cv2

    batch = np.empty((len(frames_bgr), size, size, 3), dtype=np.float32)
    for i, f in enumerate(frames_bgr):
        rgb = cv2.cvtColor(cv2.resize(f, (size, size)), cv2.COLOR_BGR2RGB)
        batch[i] = rgb.astype(np.float32) / 255.0
    batch = (batch - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(batch.transpose(0, 3, 1, 2))


def embed_clip(video_path: str | Path, model: ResNet18, T: int = 16,
               size: int = 160) -> np.ndarray | None:
    """Return [T, 512] embeddings for T evenly-spaced frames, or None if unreadable.

    Frame selection mirrors eager/daisee_ingest_extended.clip_to_window_extended
    exactly (same evenly-spaced indices, same pad-forward on short reads) so deep
    and blendshape features describe the same frames.
    """
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if total <= 0:
        cap.release()
        return None
    want = {int(i) for i in np.linspace(0, total - 1, num=T, dtype=int)}

    frames, i = [], 0
    ok, frame = cap.read()
    while ok:
        if i in want:
            frames.append(frame)
        i += 1
        ok, frame = cap.read()
    cap.release()

    if not frames:
        return None
    while len(frames) < T:
        frames.append(frames[-1])

    emb = model.embed(preprocess(frames[:T], size)).numpy()
    return emb.astype(np.float32)


def embed_split(daisee_dir: str | Path, split: str, T: int = 16,
                size: int = 160, limit: int | None = None) -> tuple[np.ndarray, dict]:
    """Extract [N, T, 512] embeddings for one DAiSEE split, label order preserved."""
    from eager.daisee_ingest import _index_videos
    from eager.daisee import parse_labels

    daisee_dir = Path(daisee_dir)
    rows = parse_labels(daisee_dir / "Labels" / f"{split}Labels.csv")
    if limit is not None:
        rows = rows[:limit]
    index = _index_videos(daisee_dir / "DataSet" / split)

    model = load_encoder()
    out, dropped = [], 0
    t0 = time.perf_counter()
    for n, (clip_id, _) in enumerate(rows):
        vpath = index.get(Path(clip_id).stem) or index.get(clip_id)
        emb = None if vpath is None else embed_clip(vpath, model, T, size)
        if emb is None:
            dropped += 1
            # Zero-fill keeps row alignment with the label file, which every
            # downstream evaluation assumes.
            emb = np.zeros((T, EMBED_DIM), dtype=np.float32)
        out.append(emb)
        if n and n % 250 == 0:
            rate = (time.perf_counter() - t0) / n
            print(f"  {split} {n}/{len(rows)}  {rate*1000:.0f} ms/clip  "
                  f"eta {(len(rows)-n)*rate/60:.1f} min", flush=True)

    X = np.stack(out)
    return X, {"split": split, "clips": len(rows), "dropped": dropped,
               "frames_per_clip": T, "embed_dim": EMBED_DIM,
               "seconds": round(time.perf_counter() - t0, 1)}
