import math

import numpy as np
import pytest

from ar.metrics import (
    anchor_stability,
    percentile,
    state_distribution,
    timing_summary,
    transition_smoothness,
)


def test_percentile_endpoints_and_median():
    s = [1, 2, 3, 4, 5]
    assert percentile(s, 0.0) == 1
    assert percentile(s, 1.0) == 5
    assert percentile(s, 0.5) == 3


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4], 0.5) == pytest.approx(2.5)


def test_percentile_empty_is_nan():
    assert math.isnan(percentile([], 0.5))


def test_timing_summary_known_values():
    s = timing_summary(list(range(1, 101)), budget_ms=1000.0)
    assert s["frames"] == 100
    assert s["p50_ms"] == pytest.approx(50.5)
    assert s["max_ms"] == 100
    assert s["mean_ms"] == pytest.approx(50.5)


def test_budget_compliance_full_when_all_frames_fast():
    s = timing_summary([5.0] * 100, budget_ms=11.1)
    assert s["budget_compliance"] == 1.0
    assert s["dropped_ratio"] == 0.0


def test_dropped_counts_only_frames_over_twice_budget():
    times = [5.0] * 90 + [15.0] * 5 + [25.0] * 5
    s = timing_summary(times, budget_ms=10.0)
    assert s["budget_compliance"] == pytest.approx(0.90)
    assert s["dropped_ratio"] == pytest.approx(0.05)


def test_fps_derived_from_median_resists_a_single_stall():
    s = timing_summary([10.0] * 99 + [1000.0], budget_ms=11.1)
    assert s["fps_from_p50"] == pytest.approx(100.0, rel=1e-3)
    assert s["mean_ms"] > 15  # the mean is dragged up; the median is not


def test_timing_summary_empty():
    assert timing_summary([])["frames"] == 0


def test_static_anchor_has_zero_jitter_and_drift():
    s = anchor_stability([[1.0, 2.0, 3.0]] * 50)
    assert s["jitter_rms_m"] == pytest.approx(0.0, abs=1e-12)
    assert s["drift_m"] == pytest.approx(0.0, abs=1e-12)


def test_jitter_rms_against_known_ground_truth():
    # Two points symmetric about the mean, 0.1 m out on x -> RMS is exactly 0.1
    s = anchor_stability([[-0.1, 0, 0], [0.1, 0, 0]])
    assert s["jitter_rms_m"] == pytest.approx(0.1)


def test_drift_is_separate_from_jitter():
    positions = [[i * 0.01, 0, 0] for i in range(11)]
    s = anchor_stability(positions)
    assert s["drift_m"] == pytest.approx(0.1)
    assert s["jitter_rms_m"] > 0


def test_max_deviation_exceeds_rms_for_a_single_excursion():
    s = anchor_stability([[0, 0, 0]] * 9 + [[0.5, 0, 0]])
    assert s["max_deviation_m"] > s["jitter_rms_m"]


def test_anchor_stability_rejects_wrong_shape():
    with pytest.raises(ValueError):
        anchor_stability([[0.0, 1.0], [1.0, 2.0]])


def test_anchor_stability_empty():
    assert anchor_stability([])["samples"] == 0


def test_transition_smoothness_on_a_static_sequence():
    s = transition_smoothness([1.5] * 100, [18.0] * 100)
    assert s["max_depth_delta_m"] == pytest.approx(0.0)
    assert s["moving_frame_ratio"] == pytest.approx(0.0)


def test_transition_smoothness_reports_the_largest_step():
    s = transition_smoothness([0.0, 0.1, 0.15, 0.5], [0.0, 1.0, 2.0, 3.0])
    assert s["max_depth_delta_m"] == pytest.approx(0.35)
    assert s["max_lateral_delta_deg"] == pytest.approx(1.0)


def test_transition_smoothness_single_sample():
    assert transition_smoothness([1.0], [1.0])["steps"] == 0


def test_state_distribution_sums_to_one():
    d = state_distribution(["focus"] * 3 + ["boredom"])
    assert sum(d.values()) == pytest.approx(1.0)
    assert d["focus"] == pytest.approx(0.75)


def test_state_distribution_empty():
    assert state_distribution([]) == {}
