"""Tests for the EngageNet cross-dataset path.

The EngageNet videos are access-controlled and not present, so these exercise
the parts that must be correct before the data arrives: label normalisation, the
declared class->binary mapping, column detection, and the feature reshaping that
has to match the DAiSEE-trained model's expected 57-dim input.
"""
import numpy as np
import pytest

from eager.engagenet_ingest import (
    CLASS_TO_BINARY, label_to_binary, normalize_class, read_labels,
)
from eager.run_cross_dataset import to_model_features


def test_class_mapping_is_the_declared_one():
    # Guards against the mapping being quietly retuned after seeing results.
    assert CLASS_TO_BINARY == {
        "highly-engaged": 1,
        "engaged": 1,
        "barely-engaged": 0,
        "not-engaged": 0,
    }


@pytest.mark.parametrize("raw,expected", [
    ("Highly-Engaged", "highly-engaged"),
    ("highly engaged", "highly-engaged"),
    ("HIGHLY_ENGAGED", "highly-engaged"),
    ("Barely-Engaged", "barely-engaged"),
    ("barely engaged", "barely-engaged"),
    ("Not-Engaged", "not-engaged"),
    ("not engaged", "not-engaged"),
    ("Disengaged", "not-engaged"),
    ("  Engaged  ", "engaged"),
])
def test_normalize_class_accepts_known_spellings(raw, expected):
    assert normalize_class(raw) == expected


def test_normalize_class_rejects_unknown_label():
    with pytest.raises(ValueError, match="unrecognised EngageNet engagement label"):
        normalize_class("somewhat-interested")


def test_label_to_binary_splits_high_from_low():
    assert label_to_binary("Highly-Engaged") == 1
    assert label_to_binary("Engaged") == 1
    assert label_to_binary("Barely-Engaged") == 0
    assert label_to_binary("Not-Engaged") == 0


def test_read_labels_detects_columns_and_maps(tmp_path):
    csv = tmp_path / "test.csv"
    csv.write_text(
        "video_name,engagement_label\n"
        "subj01_clip3.mp4,Highly-Engaged\n"
        "subj02_clip7.mp4,Not-Engaged\n"
        "subj03_clip1.mp4,Barely-Engaged\n"
    )
    df = read_labels(csv)
    assert list(df["clip_id"]) == ["subj01_clip3.mp4", "subj02_clip7.mp4", "subj03_clip1.mp4"]
    assert list(df["engagement_binary"]) == [1, 0, 0]
    assert list(df["engagement_class"]) == ["highly-engaged", "not-engaged", "barely-engaged"]


def test_read_labels_handles_alternate_column_names(tmp_path):
    csv = tmp_path / "alt.csv"
    csv.write_text("ClipID,Class\nA.mp4,Engaged\nB.mp4,Not-Engaged\n")
    df = read_labels(csv)
    assert list(df["engagement_binary"]) == [1, 0]


def test_read_labels_errors_when_columns_unidentifiable(tmp_path):
    csv = tmp_path / "bad.csv"
    csv.write_text("foo,bar\n1,2\n")
    with pytest.raises(ValueError, match="could not identify clip/label columns"):
        read_labels(csv)


def test_to_model_features_matches_daisee_layout():
    """[N, T, 1491] -> [N, 57]: 52 blendshapes + 5 derived, mean-pooled over time.

    Must match eager/per_dimension_eval.load_features_and_dims exactly, otherwise
    the DAiSEE-trained model is fed a different feature space than it saw in
    training and the cross-dataset number is meaningless.
    """
    rng = np.random.default_rng(0)
    X = rng.random((4, 16, 1491)).astype(np.float32)
    out = to_model_features(X)
    assert out.shape == (4, 57)

    expected = np.concatenate(
        [X[:, :, 0:52], X[:, :, 1486:1491]], axis=2
    ).mean(axis=1)
    np.testing.assert_allclose(out, expected, rtol=1e-6)


def test_to_model_features_ignores_raw_landmark_block():
    """The 1434-dim raw landmark block must not leak into the 57-dim vector --
    the production models were trained on blendshapes+derived only."""
    base = np.zeros((2, 8, 1491), np.float32)
    perturbed = base.copy()
    perturbed[:, :, 52:1486] = 99.0  # raw landmarks only
    np.testing.assert_allclose(to_model_features(base), to_model_features(perturbed))


def test_production_model_accepts_cross_dataset_feature_shape():
    """End-to-end shape contract against the real shipped model."""
    pickle = pytest.importorskip("pickle")
    from pathlib import Path
    p = Path("results/eager/per_dimension_models/engagement.pkl")
    if not p.exists():
        pytest.skip("production engagement model not present")
    with open(p, "rb") as f:
        bundle = pickle.load(f)

    rng = np.random.default_rng(1)
    X = to_model_features(rng.random((3, 16, 1491)).astype(np.float32))
    probs = bundle["model"].predict_proba(X)
    assert probs.shape == (3, 2)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)
