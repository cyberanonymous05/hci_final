"""Deterministic adaptation behaviour: the same input must always produce the same
adaptation decision, every time, with no dependence on call order or wall-clock
time. This is a real property required for explainability to mean anything (an
explanation is only trustworthy if the same evidence always yields the same
adaptation) and for reproducibility -- verified directly, not assumed.
"""
import numpy as np

from server.multitask_infer import MultiTaskInferencer, FEATURE_NAMES
from eager.multitask_ordinal import SharedMultiTaskOrdinal
import torch


def test_lgbm_inferencer_deterministic_across_repeated_calls():
    inferencer = MultiTaskInferencer(gate_tau=0.6)
    rng = np.random.default_rng(123)
    window = rng.random((16, len(FEATURE_NAMES))).astype(np.float32) * 0.3

    results = [inferencer.infer(window) for _ in range(10)]
    first = results[0]
    for r in results[1:]:
        assert r["state"] == first["state"]
        assert r["leading_dimension"] == first["leading_dimension"]
        assert r["confidence"] == first["confidence"]
        assert r["gate"] == first["gate"]
        for dim in first["dimensions"]:
            assert r["dimensions"][dim]["p_high"] == first["dimensions"][dim]["p_high"]
        # explanation attribution is exact SHAP (deterministic tree traversal), not sampled
        assert [e["feature"] for e in r["explanation"]] == [e["feature"] for e in first["explanation"]]
        assert [e["shap"] for e in r["explanation"]] == [e["shap"] for e in first["explanation"]]


def test_lgbm_inferencer_deterministic_across_fresh_instances():
    """A newly-constructed inferencer (fresh model load from disk) must reproduce
    the same output as any other instance -- rules out any hidden mutable state
    surviving between loads."""
    rng = np.random.default_rng(456)
    window = rng.random((16, len(FEATURE_NAMES))).astype(np.float32) * 0.3

    r1 = MultiTaskInferencer(gate_tau=0.6).infer(window)
    r2 = MultiTaskInferencer(gate_tau=0.6).infer(window)
    assert r1["state"] == r2["state"]
    assert r1["confidence"] == r2["confidence"]


def test_multitask_ordinal_forward_deterministic_in_eval_mode():
    """The neural comparison model (Finding 8) must also be deterministic at
    inference time -- eval() disables dropout, so repeated forward passes on the
    same weights and input must match exactly."""
    torch.manual_seed(0)
    model = SharedMultiTaskOrdinal()
    model.eval()
    x = torch.randn(1, 57)
    with torch.no_grad():
        out1, _ = model(x)
        out2, _ = model(x)
    for dim in out1:
        assert torch.equal(out1[dim], out2[dim])
