"""Tests for the improvement-attempt harness.

The feature cache is not present without the raw DAiSEE videos, so these cover
the pure functions: temporal aggregation (the main untried lever) and the
Validation-only threshold selection that the protocol depends on.
"""
import numpy as np
import pytest

from eager.improve_weak_dimensions import (
    AGGREGATIONS, agg_mean, agg_mean_std, agg_rich, best_threshold, macro_f1, score,
)


def test_agg_mean_matches_shipped_pipeline():
    """agg_mean must reproduce the shipped mean-pool exactly, so the baseline
    row in the comparison is genuinely the current model's feature set."""
    rng = np.random.default_rng(0)
    W = rng.random((5, 16, 57))
    np.testing.assert_allclose(agg_mean(W), W.mean(axis=1))
    assert agg_mean(W).shape == (5, 57)


def test_aggregations_have_expected_widths():
    W = np.zeros((3, 16, 57))
    assert agg_mean(W).shape == (3, 57)
    assert agg_mean_std(W).shape == (3, 114)
    assert agg_rich(W).shape == (3, 285)


def test_mean_std_preserves_mean_block():
    """The first D columns must remain the mean, so mean_std is a strict
    superset of the baseline features rather than a different space."""
    rng = np.random.default_rng(1)
    W = rng.random((4, 8, 57))
    np.testing.assert_allclose(agg_mean_std(W)[:, :57], agg_mean(W))


def test_rich_captures_temporal_variation_that_mean_discards():
    """Two clips with identical means but different dynamics must be
    distinguishable under agg_rich and identical under agg_mean -- this is the
    whole premise of the aggregation lever."""
    steady = np.full((1, 4, 2), 0.5)
    swinging = np.array([[[0.0, 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 1.0]]])

    np.testing.assert_allclose(agg_mean(steady), agg_mean(swinging))
    assert not np.allclose(agg_rich(steady), agg_rich(swinging))

    # std block (columns D..2D) is what separates them
    assert agg_rich(steady)[0, 2] == pytest.approx(0.0)
    assert agg_rich(swinging)[0, 2] == pytest.approx(0.5)


def test_rich_delta_block_is_order_sensitive():
    """The delta block is the only ordering-aware summary; permuting frames must
    change it while leaving mean/std/min/max untouched."""
    W = np.array([[[0.0], [1.0], [0.0], [1.0]]])
    permuted = np.array([[[0.0], [0.0], [1.0], [1.0]]])
    a, b = agg_rich(W), agg_rich(permuted)
    np.testing.assert_allclose(a[:, :4], b[:, :4])  # mean, std, min, max
    assert a[0, 4] != b[0, 4]                        # mean |frame-to-frame delta|


def test_all_registered_aggregations_are_callable_and_shape_stable():
    W = np.random.default_rng(2).random((6, 16, 57))
    for name, fn in AGGREGATIONS.items():
        out = fn(W)
        assert out.shape[0] == 6, name
        assert np.isfinite(out).all(), name


def test_best_threshold_recovers_a_clean_separation():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    t = best_threshold(y, p)
    assert 0.3 < t <= 0.7
    assert macro_f1(y, (p >= t).astype(int)) == pytest.approx(1.0)


def test_best_threshold_beats_default_on_imbalanced_scores():
    """On a heavily imbalanced problem the 0.5 default is often far from
    optimal; this is why the harness selects a threshold at all."""
    rng = np.random.default_rng(3)
    y = np.concatenate([np.zeros(190, int), np.ones(10, int)])
    p = np.concatenate([rng.uniform(0.0, 0.30, 190), rng.uniform(0.20, 0.45, 10)])
    t = best_threshold(y, p)
    assert macro_f1(y, (p >= t).astype(int)) >= macro_f1(y, (p >= 0.5).astype(int))


def test_score_reports_none_for_single_class_targets():
    y = np.zeros(10, int)
    s = score(y, np.linspace(0, 1, 10), 0.5)
    assert s["mcc"] is None and s["roc_auc"] is None
    assert s["macro_f1"] >= 0.0
