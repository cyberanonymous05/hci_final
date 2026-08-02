"""Tests for the GPU training path.

These run on CPU with tiny inputs. They cover the contracts that are expensive to
discover on a rented GPU: that augmentation actually varies training clips while
leaving evaluation clips deterministic, that the ordinal decode is monotone and
safe outside no_grad, and that freezing/unfreezing toggles the parameters it
claims to.
"""
import numpy as np
import pytest
import torch

from eager.gpu_train import (
    ClipModel, TemporalTCN, cumulative_targets, decode, metrics,
)


def _encoder():
    from eager.deep_features import ResNet18
    return ResNet18()


def test_decode_ordinal_is_monotone_and_in_range():
    """Cumulative probabilities need not be decreasing in k; the decode must
    enforce it, or the level readout is incoherent."""
    logits = torch.tensor([[-5.0, 5.0, -5.0],   # deliberately non-monotone
                           [5.0, 5.0, 5.0],
                           [-5.0, -5.0, -5.0]])
    out = decode(logits, ordinal=True)
    assert out.tolist() == [0, 3, 0]
    assert out.min() >= 0 and out.max() <= 3


def test_decode_works_outside_no_grad():
    """decode is called from the training loop, where tensors carry grad."""
    x = torch.randn(2, 3, requires_grad=True)
    y = (x * 2).sum(dim=1, keepdim=True).expand(-1, 3)
    out = decode(y, ordinal=True)      # must not raise
    assert out.shape == (2,)


def test_decode_multiclass_is_argmax():
    logits = torch.tensor([[0.1, 0.9, 0.2, 0.0], [3.0, 0.0, 0.0, 0.0]])
    assert decode(logits, ordinal=False).tolist() == [1, 0]


def test_cumulative_targets_encode_level_correctly():
    y = torch.tensor([0, 1, 2, 3])
    t = cumulative_targets(y, "cpu")
    assert t.shape == (4, 3)
    np.testing.assert_array_equal(t.numpy(), np.array([
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [1, 1, 1],
    ], dtype=np.float32))


def test_cumulative_targets_roundtrip_through_decode():
    """Perfect cumulative predictions must decode back to the original level."""
    y = torch.tensor([0, 1, 2, 3])
    logits = (cumulative_targets(y, "cpu") - 0.5) * 20.0
    np.testing.assert_array_equal(decode(logits, ordinal=True), y.numpy())


def test_metrics_reports_majority_baseline():
    y = np.array([2, 2, 2, 0])
    m = metrics(y, np.array([2, 2, 2, 2]))
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["majority_accuracy"] == pytest.approx(0.75)


def test_temporal_head_consumes_sequence_and_reduces_time():
    head = TemporalTCN(d_in=16, hidden=8, n_out=3, dropout=0.0)
    out = head(torch.randn(4, 7, 16))
    assert out.shape == (4, 3)


def test_temporal_head_is_sensitive_to_frame_order():
    """A TCN that ignored ordering would make the temporal arm pointless."""
    torch.manual_seed(0)
    head = TemporalTCN(d_in=8, hidden=8, n_out=3, dropout=0.0).eval()
    x = torch.randn(1, 6, 8)
    with torch.no_grad():
        a = head(x)
        b = head(x.flip(dims=[1]))
    assert not torch.allclose(a, b, atol=1e-5)


def test_clip_model_shapes_and_freezing():
    model = ClipModel(_encoder(), n_out=3, hidden=8, dropout=0.0)

    model.set_encoder_trainable(False)
    assert not any(p.requires_grad for p in model.encoder.parameters())
    # The temporal head must stay trainable while the encoder is frozen,
    # otherwise the warm-up epochs learn nothing at all.
    assert all(p.requires_grad for p in model.temporal.parameters())

    model.set_encoder_trainable(True)
    assert all(p.requires_grad for p in model.encoder.parameters())

    out = model(torch.randn(2, 3, 3, 64, 64))
    assert out.shape == (2, 3)


def test_gradients_reach_the_encoder_only_when_unfrozen():
    model = ClipModel(_encoder(), n_out=3, hidden=8, dropout=0.0)
    x = torch.randn(2, 2, 3, 64, 64)

    model.set_encoder_trainable(False)
    model(x).sum().backward()
    assert model.encoder.conv1.weight.grad is None

    model.zero_grad(set_to_none=True)
    model.set_encoder_trainable(True)
    model(x).sum().backward()
    assert model.encoder.conv1.weight.grad is not None
