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
