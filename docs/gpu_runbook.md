# GPU runbook

Everything here is ready to run; nothing needs writing when the GPU arrives. The
CPU results it builds on are in `results/eager/` and summarised in the paper.

## 0. Before anything

    pip install -r requirements.txt
    python -m pytest tests/test_gpu_train.py -q     # 10 tests, ~1s, no GPU needed

The data must be in place (`README.md`, "Data"). Verify 8571/8571 clips match
before spending GPU hours on a partial dataset.

## 1. Baseline reproduction (~1 h on an A100)

Confirms the harness works end to end and reproduces the CPU-era number before
anything is changed.

    python -m eager.gpu_train --dimension Engagement \
        --frames 16 --image-size 160 --epochs 10 --seeds 1

Expect roughly 51-53% four-level accuracy, matching the CPU runs. If it lands far
outside that, stop and investigate rather than proceeding.

## 2. Full-scale run (~4-6 h)

    python -m eager.gpu_train --dimension Engagement \
        --frames 32 --image-size 224 --batch-size 16 \
        --epochs 40 --freeze-epochs 3 --seeds 3

Defaults already include the things the CPU run lacked: per-clip augmentation
(crop, flip, colour, temporal jitter), OneCycle schedule, label smoothing,
gradient clipping, AMP, and gradual unfreezing.

## 3. Face-pretrained encoder -- the biggest expected single gain

ImageNet features are not face-specialised. A VGGFace2 or MS-Celeb ResNet-18
checkpoint should be worth more than any other change here.

    python -m eager.gpu_train --dimension Engagement \
        --encoder-weights /path/to/vggface2_resnet18.pth \
        --frames 32 --image-size 224 --epochs 40 --seeds 3

`_load_custom` tolerates key mismatches and prints what it could not load; check
that line, because a checkpoint that silently loads nothing will look like a
disappointing result rather than a broken one.

## 4. If overfitting persists

The CPU run peaked at epoch 0 and declined. If that repeats:

    --subject-val          # hold out whole subjects from Train for selection
    --freeze-epochs 10     # longer warm-up before unfreezing
    --weight-decay 0.1
    --label-smoothing 0.2

`--subject-val` is the important one: it leaves the official Validation split
untouched, so selection cannot quietly exploit it.

## 5. Remaining dimensions

    for d in Boredom Confusion Frustration; do
      python -m eager.gpu_train --dimension "$d" \
          --frames 32 --image-size 224 --epochs 40 --seeds 3 \
          --out "results/eager/gpu_train_${d}.json"
    done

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
