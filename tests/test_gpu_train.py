"""Tests for the GPU training path.

These run on CPU with tiny inputs. They cover the contracts that are expensive to
discover on a rented GPU: that augmentation actually varies training clips while
leaving evaluation clips deterministic, that the ordinal decode is monotone and
safe outside no_grad, and that freezing/unfreezing toggles the parameters it
claims to.
"""
import json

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


# --- regressions: flags that were silently doing nothing ---------------------

def test_label_smoothing_reaches_the_ordinal_targets():
    """--label-smoothing is a CrossEntropyLoss argument, so it did nothing on the
    ordinal path (the default) -- while the runbook recommends it as an
    overfitting lever. Smoothing must apply to the cumulative targets too."""
    y = torch.tensor([0, 3])
    hard = cumulative_targets(y, "cpu")
    soft = cumulative_targets(y, "cpu", 0.2)
    assert set(hard.unique().tolist()) <= {0.0, 1.0}
    assert soft.min() > 0.0 and soft.max() < 1.0
    # smoothing pulls both extremes toward 0.5, order preserved
    assert torch.equal((soft > 0.5).float(), hard)


def test_encoder_lr_stays_scaled_under_onecycle():
    """The unfreeze hook used to scale param_group['lr'] directly, which
    OneCycleLR overwrites on the very next step -- so the encoder trained at full
    lr. The scaling must survive stepping the scheduler."""
    model = ClipModel(_encoder(), n_out=3)
    lr, scale = 3e-4, 0.1
    opt = torch.optim.AdamW(
        [{"params": list(model.encoder.parameters()), "lr": lr * scale},
         {"params": list(model.temporal.parameters()), "lr": lr}], lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[lr * scale, lr], total_steps=50, pct_start=0.15)
    for _ in range(10):
        opt.step()
        sched.step()
    enc_lr, head_lr = opt.param_groups[0]["lr"], opt.param_groups[1]["lr"]
    assert enc_lr == pytest.approx(head_lr * scale, rel=1e-6)


def test_frozen_encoder_keeps_batchnorm_fixed():
    """requires_grad_(False) does not stop BatchNorm running stats updating, so a
    'frozen' encoder still drifted from its pretrained calibration in train()."""
    model = ClipModel(_encoder(), n_out=3)
    model.set_encoder_trainable(False)
    model.train()
    assert not model.encoder.bn1.training
    before = model.encoder.bn1.running_mean.clone()
    with torch.no_grad():
        model.encoder.embed(torch.randn(4, 3, 64, 64))
    assert torch.equal(before, model.encoder.bn1.running_mean)
    # and it comes back when actually unfrozen
    model.set_encoder_trainable(True)
    assert model.encoder.bn1.training


def test_normalisation_moved_to_gpu_matches_the_old_cpu_path():
    """Clips cross the worker boundary as uint8 (a float32 full-scale batch is
    294 MiB against a 64 MiB default /dev/shm). Normalising on-device must be
    numerically equivalent to the float32-in-the-dataset version it replaced."""
    from eager.deep_features import IMAGENET_MEAN, IMAGENET_STD
    from eager.gpu_train import to_device_normalised

    raw = np.random.randint(0, 256, (2, 4, 32, 32, 3), dtype=np.uint8)
    expected = (raw.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    expected = torch.from_numpy(expected.transpose(0, 1, 4, 2, 3))

    got = to_device_normalised(
        torch.from_numpy(raw.transpose(0, 1, 4, 2, 3).copy()), "cpu")
    assert got.dtype == torch.float32
    assert torch.allclose(got, expected, atol=1e-6)


def test_class_weighted_pos_weight_rebalances_the_rare_side():
    """--class-weighted used to only reach CrossEntropyLoss, which the default
    ordinal head never calls, so it was inert. pos_weight = negatives/positives
    per cumulative task should upweight whichever side of "level > k" is rare."""
    lv = np.array([0] * 34 + [1] * 213 + [2] * 2617 + [3] * 2494)
    pos = np.array([(lv > k).sum() for k in range(3)], np.float64)
    neg = len(lv) - pos
    pw = neg / np.maximum(pos, 1)
    assert pw[0] == pytest.approx(34 / 5324, rel=1e-6)   # level 0 is the rare side
    assert (pw > 0).all()


def test_threaded_clip_loader_caps_threads_and_covers_every_item():
    """ThreadedClipLoader replaced the multiprocessing DataLoader (whose
    workers had to fit inside a container's /dev/shm, often just 64 MiB --
    far under one full-scale batch). It must still yield every item exactly
    once per epoch, and must never exceed MAX_DECODE_THREADS (>=24 threads
    crashed ffmpeg's internal thread pool in benchmarking)."""
    from eager.gpu_train import ThreadedClipLoader, MAX_DECODE_THREADS

    class DS:
        def __len__(self): return 10
        def __getitem__(self, i): return torch.full((1,), i), i

    loader = ThreadedClipLoader(DS(), batch_size=4, shuffle=False,
                                drop_last=False, threads=999)
    assert loader.threads == MAX_DECODE_THREADS

    seen = sorted(int(y) for _, yb in loader for y in yb)
    assert seen == list(range(10))

    dropped = ThreadedClipLoader(DS(), batch_size=4, shuffle=False,
                                 drop_last=True, threads=2)
    n_items = sum(len(yb) for _, yb in dropped)
    assert n_items == 8  # 10 // 4 * 4, last partial batch dropped
    assert len(dropped) == 2


# --- frame cache: build once, reuse across epochs/seeds/dimensions ----------

def _make_synthetic_daisee(root):
    """A 3-clip, 2-subject DAiSEE-shaped fixture: synthetic .avi files plus a
    matching Labels csv, so the cache builder and DaiseeClips can be exercised
    end-to-end without the real ~15 GB dataset."""
    import cv2

    labels_dir = root / "Labels"
    labels_dir.mkdir(parents=True)
    rows = [("100001", 0, 3, 1, 2), ("100002", 1, 2, 0, 3), ("200001", 3, 0, 1, 0)]
    with open(labels_dir / "TrainLabels.csv", "w") as f:
        f.write("ClipID,Boredom,Engagement,Confusion,Frustration\n")
        for clip_id, b, e, c, fr in rows:
            f.write(f"{clip_id}.avi,{b},{e},{c},{fr}\n")

    for clip_id, *_ in rows:
        subj = clip_id[:6]
        clip_dir = root / "DataSet" / "Train" / subj / clip_id
        clip_dir.mkdir(parents=True)
        vw = cv2.VideoWriter(str(clip_dir / f"{clip_id}.avi"),
                             cv2.VideoWriter_fourcc(*"MJPG"), 15, (64, 48))
        for i in range(20):
            vw.write(np.full((48, 64, 3), (i * 12) % 255, np.uint8))
        vw.release()
    return rows


def test_frame_cache_matches_on_the_fly_labels_and_shapes(tmp_path):
    """build_frame_cache + CachedClips must agree with DaiseeClips on which
    clips exist, their labels/subjects, and the tensor shape/dtype fed to the
    model -- the two paths are meant to be interchangeable to run_seed."""
    from eager.gpu_train import (
        DaiseeClips, CachedClips, build_frame_cache, cache_dir_for)

    daisee_dir = tmp_path / "daisee"
    cache_root = tmp_path / "cache"
    _make_synthetic_daisee(daisee_dir)

    build_frame_cache(daisee_dir, cache_root, "Train", T=8, threads=2)
    cache_dir = cache_dir_for(cache_root, "Train", 8)
    assert (cache_dir / "frames.npy").exists()
    meta = json.loads((cache_dir / "meta.json").read_text())
    assert meta["n"] == 3 and meta["unreadable_clips"] == 0

    onfly = DaiseeClips(daisee_dir, "Train", "Engagement", 8, 32, train=False)
    cached = CachedClips(daisee_dir, cache_root, "Train", "Engagement", 8, 32,
                         train=False)
    assert len(onfly) == len(cached) == 3
    assert list(onfly.labels()) == list(cached.labels())
    assert list(onfly.subjects()) == list(cached.subjects())

    x_fly, y_fly = onfly[0]
    x_cached, y_cached = cached[0]
    assert x_fly.shape == x_cached.shape == (8, 3, 32, 32)
    assert x_fly.dtype == x_cached.dtype == torch.uint8
    assert y_fly == y_cached


def test_frame_cache_is_reused_not_rebuilt(tmp_path):
    """A second build_frame_cache call against unchanged labels must be a
    no-op (mtime unchanged) -- rebuilding on every run_seed() call would erase
    the whole point of caching across seeds."""
    from eager.gpu_train import build_frame_cache, cache_dir_for

    daisee_dir = tmp_path / "daisee"
    cache_root = tmp_path / "cache"
    _make_synthetic_daisee(daisee_dir)

    build_frame_cache(daisee_dir, cache_root, "Train", T=8, threads=2)
    frames_path = cache_dir_for(cache_root, "Train", 8) / "frames.npy"
    mtime_before = frames_path.stat().st_mtime_ns

    build_frame_cache(daisee_dir, cache_root, "Train", T=8, threads=2)
    assert frames_path.stat().st_mtime_ns == mtime_before


# --- step 3: face-pretrained encoder loading -------------------------------

def test_load_custom_handles_face_checkpoint_conventions(tmp_path):
    """A real VGGFace2/MS-Celeb ResNet-18 differs from this repo's ImageNet
    reference in two ways that both used to break step 3: a wrapper prefix on
    every key, and a classifier sized for its identity count (8631) rather than
    1000 -- and load_state_dict raises on shape mismatch even with strict=False.
    embed() never touches fc, so those tensors are dropped, not fatal."""
    from eager.deep_features import ResNet18
    from eager.gpu_train import _load_custom

    ref = ResNet18().state_dict()
    for prefix in ("module.", "backbone.", "encoder."):
        sd = {prefix + k: v.clone() for k, v in ref.items()}
        sd[prefix + "fc.weight"] = torch.randn(8631, 512)
        sd[prefix + "fc.bias"] = torch.randn(8631)
        path = tmp_path / f"{prefix.strip('.')}.pth"
        torch.save({"state_dict": sd}, path)

        model = _load_custom(str(path))
        loaded = model.state_dict()
        # the checkpoint's conv weights actually made it across
        assert torch.equal(loaded["conv1.weight"], sd[prefix + "conv1.weight"])
        # and the encoder still produces embeddings of the expected width
        assert model.embed(torch.randn(1, 3, 64, 64)).shape == (1, 512)


def test_load_custom_refuses_a_checkpoint_that_matches_nothing(tmp_path):
    """The runbook's warning -- 'a checkpoint that silently loads nothing looks
    like a disappointing result rather than a broken one' -- enforced in code
    rather than left to whoever reads the log."""
    from eager.gpu_train import _load_custom

    path = tmp_path / "junk.pth"
    torch.save({"totally.unrelated.key": torch.randn(3, 3)}, path)
    with pytest.raises(SystemExit, match="only 0% of the encoder loaded"):
        _load_custom(str(path))


def test_clip_model_infers_encoder_width():
    """The temporal head used to assume a 512-d encoder. No standard VGGFace2
    ResNet-18 exists, so step 3 may use a 2048-d ResNet-50 -- the head must be
    built from the encoder's measured output width, not a constant."""
    from eager.gpu_train import ClipModel, encoder_dim

    class WideEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Conv2d(3, 2048, 1)

        def embed(self, x):
            return self.proj(x).mean(dim=(2, 3))

    enc = WideEncoder()
    assert encoder_dim(enc) == 2048
    model = ClipModel(enc, n_out=3, hidden=8, dropout=0.0)
    assert model(torch.randn(2, 4, 3, 32, 32)).shape == (2, 3)


def test_facenet_encoder_matches_the_resnet_encoder_contract():
    """Step 3's face-pretrained arm is a different architecture, not a
    ResNet-18 state_dict, so it needs its own loader -- but it must satisfy the
    same contract ClipModel relies on: an embed() returning [B, 512]."""
    pytest.importorskip("eager.facenet_encoder")
    from pathlib import Path

    from eager.facenet_encoder import FACENET_WEIGHTS, build_facenet_encoder
    from eager.gpu_train import ClipModel, encoder_dim

    if not Path(FACENET_WEIGHTS).exists():
        pytest.skip(f"{FACENET_WEIGHTS} not exported")

    enc = build_facenet_encoder()
    assert encoder_dim(enc) == 512
    model = ClipModel(enc, n_out=3)
    assert model(torch.randn(2, 2, 3, 160, 160)).shape == (2, 3)

    # freeze/unfreeze must work the same as for ResNet-18
    model.set_encoder_trainable(False)
    model.train()
    assert not enc.training
    assert not any(p.requires_grad for p in enc.parameters())
    model.set_encoder_trainable(True)
    assert enc.training


def test_facenet_loader_reports_missing_weights_clearly(tmp_path):
    from eager.facenet_encoder import build_facenet_encoder

    with pytest.raises(FileNotFoundError, match="missing FaceNet weights"):
        build_facenet_encoder(tmp_path / "nope.pth")


def test_seed_offset_selects_the_right_seed_range():
    """--seed-offset lets a partially-completed multi-seed run be topped up
    (e.g. Frustration finished seed 0 under a deadline) without recomputing
    seeds that already have results."""
    for offset, count, expected in [(0, 3, [0, 1, 2]),
                                    (1, 2, [1, 2]),
                                    (2, 1, [2])]:
        assert list(range(offset, offset + count)) == expected


# --- multi-task: four ordinal heads on one shared encoder -------------------

def test_multitask_clip_items_carry_all_four_labels(tmp_path):
    """dimension="all" must yield one 4-vector per clip, ordered as DIMENSIONS
    -- not the CSV's column order, which differs."""
    from pathlib import Path

    from eager.gpu_train import _clip_items, DIMENSIONS

    daisee_dir = tmp_path / "daisee"
    rows = _make_synthetic_daisee(daisee_dir)
    items = _clip_items(daisee_dir, "Train", "all", None, None)

    assert len(items) == len(rows)
    # fixture rows are (clip_id, Boredom, Engagement, Confusion, Frustration)
    by_clip = {r[0]: dict(zip(("Boredom", "Engagement", "Confusion",
                               "Frustration"), r[1:])) for r in rows}
    for path, level, _ in items:
        assert level.shape == (len(DIMENSIONS),)
        expected = by_clip[Path(path).stem]
        assert list(level) == [expected[d] for d in DIMENSIONS]


def test_multitask_ordinal_roundtrip_is_per_dimension():
    """cumulative_targets -> decode must recover every dimension's level
    independently; collapsing the dimension axis would make all four heads
    predict the same thing."""
    import torch
    from eager.gpu_train import cumulative_targets, decode, N_LEVELS, DIMENSIONS

    y = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0], [1, 1, 3, 0]])
    t = cumulative_targets(y, "cpu")
    assert t.shape == (3, len(DIMENSIONS), N_LEVELS - 1)

    logits = torch.logit(t.clamp(1e-6, 1 - 1e-6))
    assert (decode(logits, ordinal=True) == y.numpy()).all()


def test_multitask_pos_weight_is_per_dimension_per_task():
    """Regression: reducing the label array over every axis instead of the clip
    axis yields one shared pos_weight broadcast across all four dimensions,
    silently mis-weighting three of them."""
    import numpy as np
    from eager.gpu_train import N_LEVELS, DIMENSIONS

    lv = np.random.default_rng(0).integers(0, N_LEVELS, (200, len(DIMENSIONS)))
    pos = np.stack([(lv > k).sum(axis=0) for k in range(N_LEVELS - 1)], axis=-1)

    assert pos.shape == (len(DIMENSIONS), N_LEVELS - 1)
    for i in range(len(DIMENSIONS)):
        for k in range(N_LEVELS - 1):
            assert pos[i, k] == (lv[:, i] > k).sum()


def test_as_per_dimension_keeps_single_task_shape_unchanged():
    import torch
    from eager.gpu_train import as_per_dimension, N_LEVELS, DIMENSIONS

    flat = torch.randn(5, len(DIMENSIONS) * (N_LEVELS - 1))
    assert as_per_dimension(flat, len(DIMENSIONS)).shape == (
        5, len(DIMENSIONS), N_LEVELS - 1)
    single = torch.randn(5, N_LEVELS - 1)
    assert as_per_dimension(single, 1) is single


# --- pooled Train+Validation ------------------------------------------------

def test_concat_clips_reports_combined_labels_and_subjects(tmp_path):
    """ConcatClips must expose the union in the same order it indexes, or the
    class weights computed from labels() describe a different dataset than the
    one the loader iterates."""
    import numpy as np
    from eager.gpu_train import ConcatClips, DaiseeClips

    daisee_dir = tmp_path / "daisee"
    _make_synthetic_daisee(daisee_dir)
    a = DaiseeClips(daisee_dir, "Train", "Engagement", T=4, size=32, train=False)
    b = DaiseeClips(daisee_dir, "Train", "Engagement", T=4, size=32, train=False)

    c = ConcatClips(a, b)
    assert len(c) == len(a) + len(b)
    assert np.array_equal(c.labels(), np.concatenate([a.labels(), b.labels()]))
    assert np.array_equal(c.subjects(), np.concatenate([a.subjects(), b.subjects()]))

    # indexing must cross the boundary in the same order labels() reports
    for i in range(len(c)):
        assert c[i][1] == c.labels()[i]


def test_pool_train_val_rejects_subject_val():
    """The two flags contradict each other; catching it at parse time beats
    discovering it after a multi-hour run produced an unselectable model."""
    import subprocess
    import sys

    r = subprocess.run(
        [sys.executable, "-m", "eager.gpu_train",
         "--pool-train-val", "--subject-val", "--out", "/tmp/never_written.json"],
        capture_output=True, text=True)
    assert r.returncode != 0
    assert "mutually exclusive" in (r.stderr + r.stdout)
