"""Python side of the TS/Python parity contract.

The matching TypeScript side is `web/src/ar/parity.test.ts`. Both read the same
`golden.json`. If either implementation drifts, one of the two fails.
"""

import json

import pytest

from ar.golden import GOLDEN_PATH, TOLERANCE, generate


def test_golden_file_is_committed():
    assert GOLDEN_PATH.exists(), (
        f"missing {GOLDEN_PATH}. Regenerate with `python -m ar.golden`."
    )


def test_golden_file_matches_current_python_implementation():
    # Fails if the Python controller changed without regenerating the golden vectors.
    committed = json.loads(GOLDEN_PATH.read_text())
    current = generate()

    assert committed["sequence"] == current["sequence"]
    assert len(committed["frames"]) == len(current["frames"])

    for i, (a, b) in enumerate(zip(committed["frames"], current["frames"])):
        assert a["state"] == b["state"], f"frame {i}: state mismatch"
        assert a["anchor"] == b["anchor"], f"frame {i}: anchor mismatch"
        assert a["panels"] == b["panels"], f"frame {i}: panels mismatch"
        assert a["anyClamp"] == b["anyClamp"], f"frame {i}: clamp flag mismatch"
        for k in ("depth_m", "angular_size_deg", "lateral_offset_deg", "opacity", "damping"):
            assert a[k] == pytest.approx(b[k], abs=TOLERANCE), (
                f"frame {i}: {k} drifted — regenerate with `python -m ar.golden` "
                f"and update web/src/ar/arRuleEngine.ts to match"
            )


def test_golden_summary_matches():
    committed = json.loads(GOLDEN_PATH.read_text())["summary"]
    current = generate()["summary"]
    assert committed["frames"] == current["frames"]
    assert committed["clamp_counts"] == current["clamp_counts"]
    assert committed["comfort_violation_rate"] == pytest.approx(
        current["comfort_violation_rate"], abs=TOLERANCE
    )


def test_golden_sequence_exercises_every_state():
    seq = set(json.loads(GOLDEN_PATH.read_text())["sequence"])
    assert {"focus", "boredom", "frustration", "unknown"} <= seq
    # and at least one unrecognised state, to pin the fallback behaviour
    assert seq - {"focus", "boredom", "frustration", "unknown"}


def test_golden_exercises_both_clamped_and_unclamped_frames():
    frames = json.loads(GOLDEN_PATH.read_text())["frames"]
    flags = {f["anyClamp"] for f in frames}
    assert flags == {True, False}, (
        "golden sequence must cover both constrained and unconstrained frames, "
        "otherwise parity on the clamp path is untested"
    )


# --- evidence gating: dimensions at chance must not drive adaptation ---

def test_confusion_is_excluded_from_adaptation():
    """Confusion sits at chance on held-out data (ROC-AUC 0.489). A confidence
    gate alone does not protect against it: the rule is an argmax, so a
    chance-level dimension can still win and change the interface on noise."""
    from ar.derive_state import ADAPTING_DIMENSIONS, OBSERVED_ONLY_DIMENSIONS
    assert "Confusion" not in ADAPTING_DIMENSIONS
    assert "Confusion" in OBSERVED_ONLY_DIMENSIONS
    assert "Engagement" in ADAPTING_DIMENSIONS
    assert "Boredom" in ADAPTING_DIMENSIONS


def test_adapting_dimensions_all_clear_the_auc_floor():
    from ar.derive_state import (
        ADAPTING_DIMENSIONS, DIMENSION_TEST_AUC, MIN_AUC_TO_DRIVE_ADAPTATION,
    )
    for d in ADAPTING_DIMENSIONS:
        assert DIMENSION_TEST_AUC[d] >= MIN_AUC_TO_DRIVE_ADAPTATION, d


def test_high_confusion_alone_cannot_trigger_an_adaptation():
    """Even a maximally confident Confusion prediction must not select a state."""
    import numpy as np
    from ar.derive_state import derive_states
    probs = {"Engagement": np.array([0.10]), "Boredom": np.array([0.10]),
             "Confusion": np.array([0.99]), "Frustration": np.array([0.10])}
    assert derive_states(probs, tau=0.6) == ["unknown"]


def test_gating_does_not_suppress_a_genuine_adaptation():
    import numpy as np
    from ar.derive_state import derive_states
    probs = {"Engagement": np.array([0.10]), "Boredom": np.array([0.95]),
             "Confusion": np.array([0.99]), "Frustration": np.array([0.10])}
    assert derive_states(probs, tau=0.6) == ["boredom"]


def test_explicit_dimension_list_restores_ungated_behaviour():
    """Evaluation harnesses need the pre-gating behaviour for comparison."""
    import numpy as np
    from ar.derive_state import DIMENSIONS, derive_states
    probs = {"Engagement": np.array([0.10]), "Boredom": np.array([0.10]),
             "Confusion": np.array([0.99]), "Frustration": np.array([0.10])}
    assert derive_states(probs, tau=0.6, dimensions=DIMENSIONS) == ["confusion"]
