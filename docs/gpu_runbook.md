# GPU runbook

Everything here is ready to run; nothing needs writing when the GPU arrives. The
CPU results it builds on are in `results/eager/` and summarised in the paper.

## 0. Before anything

    pip install -r requirements.txt
    python -m pytest tests/test_gpu_train.py -q     # 13 tests, ~6s, no GPU needed

On headless Linux also swap the GUI OpenCV build for the headless wheel, or the
first training batch dies on `libxcb.so.1` (setup and the test suite both pass
without it, because indexing the dataset never imports cv2):

    pip install opencv-python-headless==4.13.0.92

The data must be in place (`README.md`, "Data"). Verify 8571/8571 clips match
before spending GPU hours on a partial dataset.

Then smoke-test the whole loop on a handful of clips -- minutes, not hours:

    python -m eager.gpu_train --dimension Engagement --limit 120 \
        --frames 16 --image-size 160 --epochs 2 --seeds 1 \
        --out /tmp/smoke.json --overwrite

Each run refuses to overwrite an existing `--out`, so give every run below its
own path: the runs are all Engagement and would otherwise clobber each other,
and the comparison table needs all of them.

### VRAM

Measured with ResNet-18 + TCN, AMP on, at `--frames 32 --image-size 224`:
roughly **0.4 GB per clip in the batch**, so `--batch-size 16` peaks near
**6.5 GB**. Step 1 (16 frames, 160 px) needs about 1.7 GB. Check the card is
actually free -- a shared GPU with another job on it will OOM at step 2 -- and
drop to `--batch-size 8` if it is not.

### /dev/shm

DataLoader workers pass decoded clips to the main process through shared memory,
which on Linux is backed by `/dev/shm` regardless of sharing strategy -- and
containers commonly cap it at 64 MiB, far below a single full-scale batch
(73.5 MiB at `--frames 32 --image-size 224 --batch-size 16`). `_safe_worker_count`
now sizes `--workers` down to what actually fits and prints when it does, instead
of crashing with "No space left on device" partway into epoch 0. With a 64 MiB
cap this can mean very few workers -- if training is decode-bound, a host with a
larger `/dev/shm` (or `--shm-size` raised at container start, which needs to
happen outside this session) helps more than any script change.

## 1. Baseline reproduction (~1 h on an A100; on an RTX 3090 with a constrained
`/dev/shm`, decode-bound throughput can push this closer to ~2 h -- see the
`/dev/shm` note above)

Confirms the harness works end to end and reproduces the CPU-era number before
anything is changed.

    python -m eager.gpu_train --dimension Engagement \
        --frames 16 --image-size 160 --epochs 10 --seeds 1 \
        --out results/eager/gpu_train_baseline.json

Expect roughly 51-53% four-level accuracy, matching the CPU runs. If it lands far
outside that, stop and investigate rather than proceeding.

## 2. Full-scale run (~4-6 h)

    python -m eager.gpu_train --dimension Engagement \
        --frames 32 --image-size 224 --batch-size 16 \
        --epochs 40 --freeze-epochs 3 --seeds 3 \
        --out results/eager/gpu_train_fullscale.json

Defaults already include the things the CPU run lacked: per-clip augmentation
(crop, flip, colour, temporal jitter), OneCycle schedule, label smoothing,
gradient clipping, AMP, and gradual unfreezing.

## 3. Face-pretrained encoder -- the biggest expected single gain

ImageNet features are not face-specialised, so a face-pretrained encoder should
be worth more than any other change here.

**There is no standard VGGFace2 ResNet-18.** The published VGGFace2 weights are
ResNet-50 / SE-ResNet-50 (cydonia999/VGGFace2-pytorch); the only ResNet-18 face
checkpoints are third-party with unclear provenance. This project therefore uses
FaceNet's **InceptionResnetV1 trained on VGGFace2** (facenet-pytorch, MIT): its
512-d embedding matches the temporal head exactly and it is the most
reproducibly obtainable face encoder. The architecture is vendored in
`eager/facenet_encoder.py` (see that module's docstring for why it is vendored
rather than depended on).

    python -m eager.gpu_train --dimension Engagement \
        --encoder-arch facenet \
        --frames 32 --image-size 224 --batch-size 16 \
        --epochs 40 --freeze-epochs 3 --seeds 3 --cache \
        --out results/eager/gpu_train_facenet.json

Weights live at `model/facenet_vggface2_inceptionresnetv1.pth`; if absent,
`build_facenet_encoder` raises with the exact export command (run it in a
throwaway venv -- facenet-pytorch pulls torchvision, which can conflict with
this project's pinned torch).

**Report this as "face-pretrained encoder vs ImageNet encoder", not as one
pretraining swapped on a fixed backbone** -- InceptionResnetV1 (23.5M params) is
a different architecture from ResNet-18 (11.7M), so backbone and pretraining
move together. That confound is unavoidable given no VGGFace2 ResNet-18 exists,
and stating it is cheaper than having a reviewer find it.

For a ResNet-18-shaped checkpoint, `--encoder-weights` still routes through
`_load_custom`, which strips common wrapper prefixes, drops classifier tensors
sized for another label set, and *raises* if under
`MIN_ENCODER_LOAD_FRACTION` of the encoder loaded -- a checkpoint that silently
loads nothing would otherwise read as a weak result rather than a broken run.

## 4. If overfitting persists

First, read the gap correctly. The CPU run's "seven-point val/test gap" is mostly
not a generalisation gap -- the two splits have different class balance:

| Split | Majority | CPU-era observed | Margin over baseline |
|---|---|---|---|
| Validation | 56.9% | 58.3% | **+1.4 pts** |
| Test | 49.4% | 51.6% | **+2.2 pts** |

The raw val-test difference is 6.7 points; the difference between the two
splits' majority baselines is 7.5. Relative to its own baseline the model did
slightly *better* on Test than on Validation. So the CPU result is not primarily
a memorisation story -- it is a model barely above trivial on both splits, which
points at representation and data volume rather than regularisation. `--out` JSON
and the final line now report margin over majority for both splits; compare
those, never raw val against raw test.

The epoch-0 peak is still real, and if it repeats:

    --subject-val          # hold out whole subjects from Train for selection
    --freeze-epochs 10     # longer warm-up before unfreezing
    --weight-decay 0.1
    --label-smoothing 0.2

`--subject-val` is the important one: it leaves the official Validation split
untouched, so selection cannot quietly exploit it.

## 5. Remaining dimensions

    for d in Boredom Confusion Frustration; do
      python -m eager.gpu_train --dimension "$d" \
          --frames 32 --image-size 224 --batch-size 16 \
          --epochs 40 --freeze-epochs 3 --seeds 3 --cache \
          --out "results/eager/gpu_train_${d}.json"
    done

`--cache` costs nothing extra here: the frame cache is keyed on split and
`--frames` only, and all four dimensions label the same clips, so these reuse
the cache step 2 already built (verified: identical labels and subjects against
the on-the-fly loader for every dimension).

These three are 79-95% single-class, so accuracy is near-uninformative for them
(`README.md`, "Reading the numbers"). Report QWK and margin over majority.

Confusion is at chance across everything tried on CPU. If the GPU run does not
move it either, that is a result worth reporting, not a failure.

## What to report either way

Both arms, side by side. The blendshape model stays the deployed explainable
estimator; the deep model is the accuracy claim. The gap between them is the
measured cost of interpretability, which is a contribution in itself -- no DAiSEE
paper currently reports it.

Update the paper with:

    python make_paper_figures.py
    cd docs/manuscript && pdflatex manuscript.tex

## Honest expectations

| Change | Expected |
|---|---|
| Baseline reproduction | 51-53% |
| Full-scale + augmentation | 54-58% |
| Face-pretrained encoder | 58-64% |
| Published ResNet+TCN | 63.9% |
| Published Bag of States | 66.6% |

Matching 66.6% is not assured. The binding constraint may be data volume rather
than compute: 5,358 training clips is small for an 11.7M-parameter encoder, which
is exactly what the epoch-0 peak suggests.
