"""Deep per-dimension inference for the two dimensions the blendshape models
cannot serve.

The deployed 57-feature LightGBM models are the better estimator for Engagement
(ROC-AUC 0.722) and Boredom (0.637), and are at chance for Confusion (0.510) and
Frustration (0.528) -- so those two could never drive an interface change, which
is why `ar.derive_state` excludes them. The multi-task ResNet-18 + TCN reverses
that ordering exactly:

| dimension   | blendshape | deep  |
|-------------|------------|-------|
| Engagement  | **0.722**  | 0.579 |
| Boredom     | **0.637**  | 0.560 |
| Confusion   | 0.510      | **0.687** |
| Frustration | 0.528      | **0.741** |

So neither model is deployed wholesale: each dimension is served by whichever
estimator actually measures it (`results/eager/deep_binary_metrics.json`,
`results/eager/per_class_analysis.json`).

Two details that matter for correctness rather than speed:

  * **p_high comes off the ordinal head as P(level > 1)**, matching the project's
    `high = level >= 2` convention. No second model, no refitting.

  * **The operating threshold is not 0.5.** A head trained on 78%-single-class
    data puts almost all its mass below 0.5 -- at 0.5 the Frustration output
    fires on 0.0% of clips despite ranking them well (AUC 0.741). Thresholds are
    selected on Validation by macro-F1 and stored in
    `results/eager/deep_binary_thresholded.json`; using 0.5 here would ship a
    model that looks broken while being the better estimator.

The encoder consumes a 32-frame window (~3.2 s at 10 fps), so this is inherently
a windowed estimate rather than a per-frame one, and is recomputed every
`stride` frames with the previous result held in between. That is a property of
the model, not a performance compromise -- Confusion and Frustration do not
change meaningfully within 300 ms anyway.
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np

# The deployed artifact, deliberately a stable name rather than a training
# output: training checkpoints are gitignored and proliferate (one per run per
# seed), so pointing the live server at one means the deep arm silently fails to
# load on any machine that did not run training. This path is the single
# .gitignore exception.
CHECKPOINT = Path("results/eager/gpu_checkpoints/deployed_multitask.pt")
# Where it came from, for provenance: gpu_train_multitask_final, seed 0,
# 3-seed run at 40 epochs (results/eager/gpu_train_multitask_final.json).
CHECKPOINT_SOURCE = "gpu_train_multitask_final_all_seed0.pt"
THRESHOLDS = Path("results/eager/deep_binary_thresholded.json")

# Dimensions this estimator serves. The other two stay on the blendshape models,
# which measure them better.
DEEP_DIMENSIONS = ("Confusion", "Frustration")

# Measured on DAiSEE Test, results/eager/deep_binary_metrics.json.
DEEP_TEST_AUC = {"Confusion": 0.687, "Frustration": 0.741}

DEFAULT_THRESHOLDS = {"Confusion": 0.33, "Frustration": 0.20}


class DeepDimensionInferencer:
    """Rolling-window deep estimator for Confusion and Frustration.

    Degrades to `available = False` rather than raising when torch or the
    checkpoint is missing: the server must still serve the blendshape dimensions
    on a machine without a GPU or without the (50 MB, gitignored) weights, and a
    study session should not die because the deep arm is absent.
    """

    # Measured on this box: 10.6 ms per window on CUDA, 285.6 ms on CPU. The
    # call is synchronous inside the socket handler, so on CPU a 10-frame stride
    # would stall the 10 fps stream for ~3 frames every second. Recomputing once
    # per window instead (32 frames, 3.2 s) drops that to ~9% duty cycle, and
    # costs nothing real: the estimate is over a 3.2 s window regardless, so
    # refreshing it faster than the window slides buys precision that is not
    # there.
    STRIDE_BY_DEVICE = {"cuda": 10, "cpu": 32}

    def __init__(self, checkpoint: Path = CHECKPOINT, frames: int = 32,
                 size: int = 224, stride: int | None = None,
                 device: str | None = None):
        self.frames, self.size = frames, size
        self.stride = stride if stride is not None else 10
        self.buf: deque = deque(maxlen=frames)
        self._since = 0
        self._last: dict[str, float] | None = None
        self.available = False
        self.thresholds = dict(DEFAULT_THRESHOLDS)
        self.device = "cpu"
        self.model = None

        if THRESHOLDS.exists():
            try:
                stored = json.loads(THRESHOLDS.read_text())
                for d in DEEP_DIMENSIONS:
                    if d in stored and "threshold" in stored[d]:
                        self.thresholds[d] = float(stored[d]["threshold"])
            except Exception:
                pass   # keep the measured defaults above

        if not checkpoint.exists():
            return
        try:
            import torch
            from eager.gpu_train import DIMENSIONS, build_model

            self.torch = torch
            self.dim_index = {d: i for i, d in enumerate(DIMENSIONS)}
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            if stride is None:
                self.stride = self.STRIDE_BY_DEVICE.get(
                    self.device.split(":")[0], 32)
            ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
            cfg = ck["config"]
            self.frames = cfg.get("frames", frames)
            self.size = cfg.get("image_size", size)
            self.buf = deque(maxlen=self.frames)
            model = build_model(3 * len(DIMENSIONS), None, self.device,
                                cfg.get("encoder_arch", "resnet18"))
            model.load_state_dict(ck["model"])
            model.eval()
            self.model = model
            self.available = True
        except Exception:
            self.available = False

    def push(self, frame_bgr) -> None:
        """Add one camera frame. Resizing here keeps the buffer small (32 frames
        at 224 is ~4.6 MB) rather than holding full-resolution frames."""
        if not self.available or frame_bgr is None:
            return
        import cv2

        self.buf.append(cv2.resize(frame_bgr, (self.size, self.size)))
        self._since += 1

    def ready(self) -> bool:
        return self.available and len(self.buf) == self.buf.maxlen

    def predict(self, force: bool = False) -> dict[str, float] | None:
        """{dimension: p_high} for DEEP_DIMENSIONS, or None if not yet usable.

        Recomputed every `stride` pushes; the previous result is returned in
        between so the caller always has a value once the window has filled.
        """
        if not self.ready():
            return None
        if self._last is not None and not force and self._since < self.stride:
            return self._last

        torch = self.torch
        arr = np.stack(list(self.buf))                    # [T,H,W,3] BGR uint8
        arr = arr[..., ::-1].copy()                       # -> RGB, as trained
        x = torch.from_numpy(arr.transpose(0, 3, 1, 2))[None]   # [1,T,3,H,W]

        from eager.gpu_train import as_per_dimension, to_device_normalised

        with torch.no_grad():
            xb = to_device_normalised(x, self.device)
            with torch.autocast(device_type=self.device.split(":")[0],
                                enabled=self.device.startswith("cuda")):
                out = as_per_dimension(self.model(xb), len(self.dim_index))
            p = torch.sigmoid(out).float().cpu().numpy()
            # Cumulative probabilities must be non-increasing in k for
            # P(level > 1) to mean what it says.
            p = np.minimum.accumulate(p, axis=-1)[0]      # [D, K-1]

        self._last = {d: float(p[self.dim_index[d], 1]) for d in DEEP_DIMENSIONS}
        self._since = 0
        return self._last

    def is_high(self, dim: str, p_high: float) -> bool:
        return p_high >= self.thresholds.get(dim, 0.5)
