"""Live inference for the rewired per-dimension pipeline: 4 independent calibrated
LightGBM classifiers (eager/train_per_dimension_models.py -- empirically stronger
than the shared multi-task ordinal neural net, eager/multitask_ordinal.py, at this
data scale; see results/eager/multitask_ordinal_results.json for the comparison),
plus real per-instance SHAP-based explainability (TreeExplainer, ~4ms/call, fast
enough for live use).
"""
from __future__ import annotations

import pickle
import time
from pathlib import Path

# lightgbm must be imported before torch. Both ship their own libomp; if torch
# loads first, the OpenMP runtime it registers is the one lightgbm's unpickled
# Booster binds against, and Booster.__setstate__ segfaults. Importing lightgbm
# first makes lib_lightgbm.dylib win the registration and the two coexist.
import lightgbm  # noqa: F401  (import-order guard, not used directly)
import numpy as np
import shap

from ar.derive_state import ADAPTING_DIMENSIONS, DIM_TO_AR_STATE, OBSERVED_ONLY_DIMENSIONS
from ar.rules import normalize_state
from eager.calibrate import apply_temperature

MODEL_DIR = Path("results/eager/per_dimension_models")
DIMENSIONS = ["Engagement", "Boredom", "Confusion", "Frustration"]

BLENDSHAPE_NAMES = [
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
    "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft",
    "mouthFrownRight", "mouthFunnel", "mouthLeft", "mouthLowerDownLeft",
    "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight", "mouthPucker",
    "mouthRight", "mouthRollLower", "mouthRollUpper", "mouthShrugLower",
    "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft",
    "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft",
    "noseSneerRight",
]
DERIVED_NAMES = ["ear", "mar", "yaw", "pitch", "roll"]
FEATURE_NAMES = BLENDSHAPE_NAMES + DERIVED_NAMES  # 57, must match eager/per_dimension_eval.py layout


def activation(p_high: float, threshold: float) -> float:
    """Rescale a probability so its decision boundary sits at 0.5.

    The interface compares one number per dimension against fixed activation
    thresholds (0.5-0.6, see web/src/study/adaptationRationale.ts ACTIVATION).
    That only works when every dimension's decision boundary is at the same
    place, and under the hybrid it is not: the blendshape models are calibrated
    around 0.5, while the deep head -- trained on 78%-single-class data -- decides
    Frustration at 0.20 and Confusion at 0.33.

    Passing raw p_high to a UI expecting 0.6 would mean condense and scaffolding
    fired essentially never, while every offline metric said the model worked.
    Piecewise-linear so it is monotone and leaves calibrated dimensions
    untouched: threshold 0.5 makes this the identity.

    p_high is still reported unchanged alongside this, because it is the
    calibrated quantity the paper's ECE and Brier figures refer to.
    """
    t = min(max(float(threshold), 1e-6), 1 - 1e-6)
    p = min(max(float(p_high), 0.0), 1.0)
    return 0.5 * p / t if p <= t else 0.5 + 0.5 * (p - t) / (1 - t)


class MultiTaskInferencer:
    def __init__(self, model_dir: Path = MODEL_DIR, gate_tau: float = 0.6):
        self.models = {}
        self.temperatures = {}
        self.explainers = {}
        for dim in DIMENSIONS:
            with open(model_dir / f"{dim.lower()}.pkl", "rb") as f:
                d = pickle.load(f)
            self.models[dim] = d["model"]
            self.temperatures[dim] = d["temperature"]
            self.explainers[dim] = shap.TreeExplainer(d["model"])
        self.gate_tau = gate_tau

    def infer(self, feature_window: np.ndarray,
              deep_probs: dict | None = None,
              deep_thresholds: dict | None = None,
              adapting: list[str] | None = None) -> dict:
        """feature_window: [T, 57] real-valued per-frame features (blendshapes +
        EAR/MAR/head-pose), same layout as eager/per_dimension_eval.py. Returns the
        full explainable multi-dimension message for one WebSocket push."""
        t0 = time.perf_counter()
        if feature_window is None or len(feature_window) == 0:
            return self._unknown_msg(t0)

        x = feature_window.mean(axis=0, keepdims=True).astype(np.float32)  # [1, 57]

        dims_out = {}
        for dim in DIMENSIONS:
            probs_raw = self.models[dim].predict_proba(x)
            logits = np.log(probs_raw + 1e-12)
            probs_cal = apply_temperature(logits, self.temperatures[dim])[0]
            ph = float(probs_cal[1])
            # Blendshape models are calibrated around 0.5, so activation is the
            # identity here and existing behaviour is unchanged.
            dims_out[dim] = {"p_high": ph, "p_low": float(probs_cal[0]),
                             "activation": activation(ph, 0.5),
                             "source": "blendshape"}

        # Hybrid: whichever estimator actually measures each dimension serves it.
        # The deep arm reverses the blendshape ordering on exactly two dimensions
        # (see server/deep_infer.py), so those two are overridden when it has a
        # full window; the other two are left alone because the blendshape models
        # are better for them.
        if deep_probs:
            for dim, p_high in deep_probs.items():
                if dim in dims_out:
                    t = (deep_thresholds or {}).get(dim, 0.5)
                    dims_out[dim] = {"p_high": float(p_high),
                                     "p_low": float(1.0 - p_high),
                                     "activation": activation(p_high, t),
                                     "threshold": float(t),
                                     "source": "deep"}

        # Only dimensions with demonstrated held-out discrimination may select an
        # adaptation. All four are still reported; Confusion sits at chance and
        # would otherwise be able to win this argmax and change the interface on
        # noise. See ar/derive_state.ADAPTING_DIMENSIONS.
        drivers = adapting if adapting is not None else ADAPTING_DIMENSIONS
        # Compare on activation, not p_high: an argmax over differently-scaled
        # probabilities would let the blendshape dimensions win every frame.
        best_dim = max(drivers, key=lambda d: dims_out[d]["activation"])
        best_conf = dims_out[best_dim]["activation"]
        gate = "apply" if best_conf >= self.gate_tau else "defer"
        ar_state = normalize_state(DIM_TO_AR_STATE[best_dim]) if gate == "apply" else "unknown"

        explanation = self._explain(best_dim, x)

        return {
            "dimensions": dims_out,
            "leading_dimension": best_dim,
            "observed_only_dimensions": [d for d in DIMENSIONS if d not in drivers],
            "confidence": best_conf,
            "gate": gate,
            "state": ar_state,
            "explanation": explanation,
            "latency_ms": (time.perf_counter() - t0) * 1000,
        }

    def _explain(self, dim: str, x: np.ndarray, k: int = 3) -> list[dict]:
        """Real per-instance SHAP attribution for the leading dimension's model --
        which observed signals actually pushed THIS prediction toward 'high',
        not just which features are globally important."""
        sv = self.explainers[dim].shap_values(x)
        sv = np.asarray(sv)
        if sv.ndim == 3:  # [n_classes, 1, n_features] on some shap/lightgbm versions
            sv = sv[1, 0]
        elif sv.ndim == 2:
            sv = sv[0]
        order = np.argsort(-np.abs(sv))[:k]
        return [
            {"feature": FEATURE_NAMES[i], "value": float(x[0, i]), "shap": float(sv[i])}
            for i in order
        ]

    def _unknown_msg(self, t0: float) -> dict:
        return {
            "dimensions": {d: {"p_high": 0.0, "p_low": 1.0} for d in DIMENSIONS},
            "leading_dimension": None, "confidence": 0.0, "gate": "defer",
            "state": "unknown", "explanation": [],
            "latency_ms": (time.perf_counter() - t0) * 1000,
        }
