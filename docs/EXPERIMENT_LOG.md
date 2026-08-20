# Experiment log — deep arm

Everything run on the RTX 3090, 2026-08-12/13, with what it measured and whether
it survived replication. Written to be quoted from directly when drafting the
paper, so every number here is the number in `results/eager/*.json` rather than a
rounded retelling.

**The single most important line in this document:** seed-to-seed standard
deviation on DAiSEE four-level Engagement accuracy is **±1.2 to ±2.5 points**.
Any single-seed comparison smaller than ~5 points is uninterpretable. Two
findings were claimed and then withdrawn during this session for exactly that
reason (§6).

---

## 1. Setup

| | |
|---|---|
| Data | DAiSEE, 8,571 labelled clips (Train 5,358 / Validation 1,429 / Test 1,784), all matched 100% |
| Task | Four-level ordinal, per dimension (Engagement, Boredom, Confusion, Frustration) |
| Hardware | 1× RTX 3090 (24 GB), 24 CPU cores |
| Protocol | Select on Validation, evaluate Test once. Exception: pooled runs (§4.4) |

### Architecture — deep arm

```
clip (T=32 frames, 224x224 RGB)
  -> ResNet-18 encoder, ImageNet-pretrained, per frame        [11.7M params]
  -> [B, T, 512] embeddings
  -> TemporalTCN: 3 dilated conv blocks (dilation 1, 2, 4), hidden 256
  -> mean-pool over time
  -> Linear head
       single-task: 3 outputs (Frank-Hall cumulative ordinal, K-1 for K=4)
       multi-task:  12 outputs, viewed as [B, 4 dims, 3]
```

Loss: `BCEWithLogitsLoss` on cumulative targets `1[y > k]`, label-smoothed.
Decode: `(cummin(sigmoid(logits)) >= 0.5).sum()`, the cumulative-min enforcing
monotonicity that independently-produced logits do not guarantee.

Defaults: AdamW, lr 3e-4 (encoder at 0.1×), weight decay 0.05, label smoothing
0.1, grad clip 1.0, OneCycleLR `pct_start=0.15`, AMP on, encoder frozen for the
first 3 epochs then unfrozen at reduced lr. Per-clip augmentation: random crop
(0.85–1.0), horizontal flip, brightness/contrast jitter, temporal jitter.

### Alternative encoder

FaceNet **InceptionResnetV1**, VGGFace2-pretrained (23.5M params), vendored in
`eager/facenet_encoder.py`. Note for the paper: this is *not* the same backbone
with different pretraining — architecture and pretraining move together, because
no VGGFace2 ResNet-18 exists. Report as "face-pretrained encoder vs ImageNet
encoder".

### Deployed (blendshape) arm — for contrast

52 MediaPipe blendshapes + EAR/MAR/yaw/pitch/roll = 57 features → per-dimension
LightGBM, calibrated. 10.4 ms CPU extraction. This is what `server/` serves and
what the user study runs against.

---

## 2. Headline results, four-level Engagement

Majority baseline **49.44%**. Published SOTA: Bag of States 66.6%, ResNet+TCN
63.9% (Abedi & Khan 2021).

| Config | seeds | accuracy | margin | QWK |
|---|---|---|---|---|
| 40 ep, batch 16 (original full-scale) | 3 | 53.14 ±1.24 | +3.70 | +0.096 ±0.037 |
| 40 ep, FaceNet encoder | 3 | 51.38 ±0.79 | +1.94 | +0.083 ±0.022 |
| 8 ep, batch 32 | 3 | 54.04 ±2.54 | +4.60 | +0.091 ±0.047 |
| **8 ep, pooled Train+Val** | **3** | **56.07 ±0.55** | **+6.63** | **+0.153 ±0.005** |
| 40 ep, multi-task | 3 | 52.30 ±2.14 | +2.86 | +0.103 ±0.024 |
| 8 ep, multi-task | 3 | 53.44 ±1.82 | +4.00 | +0.109 ±0.020 |

Engagement accuracy sat at **53–54% across every configuration tried** except
the pooled run. ~10 points below published SOTA remains unclosed.

---

## 3. All four dimensions

Best per dimension, 3 seeds, whole-frame input.

| Dimension | majority | best accuracy | best QWK | config giving best QWK |
|---|---|---|---|---|
| Engagement | 49.44% | 56.07 ±0.55 | +0.153 ±0.005 | 8 ep, pooled |
| Boredom | 46.13% | 36.10 ±3.01 | +0.100 ±0.039 | 40 ep, single-task |
| Confusion | 67.26% | 67.12 ±0.39 | +0.141 ±0.019 | 40 ep, single-task |
| Frustration | 77.80% | 77.80 ±0.05 | **+0.144 ±0.021** | **8 ep, multi-task** |

Mean QWK across dimensions, by configuration:

| | mean QWK |
|---|---|
| single-task, 40 ep | +0.0861 |
| multi-task, 40 ep | +0.1041 |
| multi-task, 40 ep, face-cropped | +0.0902 |
| **multi-task, 8 ep** | **+0.1152** |

---

## 4. Findings

### 4.1 Multi-task learning rescues Frustration — CONFIRMED

The strongest result of the session.

| Frustration | QWK |
|---|---|
| single-task, plain | +0.007 ±0.005 |
| single-task, **heavily regularised** (wd 0.1, ls 0.2, freeze 10, subject-val) | **+0.005 ±0.000** |
| multi-task, 40 ep | +0.097 ±0.030 |
| **multi-task, 8 ep** | **+0.144 ±0.021** |

Separation: multi-task −2sd = **+0.102** vs single-task +2sd = **+0.018**. Not
overlapping, 3 seeds each, replicated at two schedules and once under cropping.

**The regularisation control rules out the obvious alternative explanation.**
Every anti-overfitting lever in the runbook applied to a single-task model moved
Frustration by −0.002 — nothing. So the gain is transfer from the other three
dimensions' gradients, not a regularisation side-effect of having four heads.
This is the objection a reviewer raises first, and it is closed empirically.

Mechanism to argue in the paper: Frustration is 78% single-class. Trained alone
the model collapses onto the majority and QWK sits at zero. Sharing an encoder
forces a representation that encodes facial variation the Frustration head can
then read.

### 4.2 Accuracy and QWK rank models in opposite directions — CONFIRMED

The clean exhibit for the paper's central argument:

| Frustration | accuracy | QWK |
|---|---|---|
| single-task | 77.80% (= majority exactly) | +0.007 |
| multi-task | 72.23% (−5.6 below majority) | +0.144 |

The model scoring **5.6 points worse on accuracy is the one that learned
something**. A model can post a perfect-looking 77.8% by predicting the majority
class and nothing else. Same pattern in Confusion: 67.12% → 61.53% accuracy while
QWK went +0.141 → +0.140 (unchanged).

This is stronger evidence than the majority-baseline comparison currently in the
paper, because both models are ours, trained identically, differing in one
architectural choice.

### 4.3 Face cropping does not help — NEGATIVE, clean

Measured: the subject's face occupies **4.8% of a 640×480 DAiSEE frame**, so at
224×224 input the face is rendered at ~49×49 px. Hypothesis was that this was the
binding constraint.

Implemented `eager/face_crop.py`: per-clip similarity transform (one transform
for the whole clip, so within-clip head motion is preserved), aligning the eye
line level at fixed interocular distance. Validated across 10 subjects — eyes
land at y=0.400 ±0.003, brows 0.302 ±0.007, mouth 0.717 ±0.019. **8,571/8,571
clips, zero detection failures.**

| mean QWK | |
|---|---|
| multi-task, whole frame | +0.1126 |
| multi-task, face-cropped | +0.0902 |

Cropping lost on Engagement, Boredom and Frustration; helped only Confusion
(+0.139 vs +0.125). **Interpretation:** the alignment normalises away head roll,
camera distance and position in frame — which for Engagement are signal (leaning
in vs slumping back), not nuisance. Higher facial resolution did not compensate.
Report as a measured ablation.

### 4.4 Pooling Train+Validation — best Engagement result

5,358 → 6,787 training clips (+27%), fixed 8-epoch budget, final epoch taken.

| | accuracy | QWK |
|---|---|---|
| 8 ep, standard | 54.04 ±2.54 | +0.091 ±0.047 |
| 8 ep, pooled | **56.07 ±0.55** | **+0.153 ±0.005** |

Highest of both metrics, and **variance collapsed 5–10×**. Much of what looked
like model variance across this project was *selection* variance: pooling removes
model selection entirely (no held-out set, so the final epoch is taken), and the
seed spread largely disappears with it.

Methodological guard, built into the code rather than left to discipline: the
epoch budget must be fixed beforehand by runs that never train on Validation;
`--pool-train-val` and `--subject-val` are mutually exclusive at parse time; and
`validation_accuracy_mean` is written as `null` rather than a number, because
Validation was trained on and any score there would be misread as held-out.

Caveat for the paper: at 2sd the error bars still graze the 40-epoch run's. The
mean is clearly higher and far more stable; do not claim separation.

### 4.5 Batch size 48 — fits, no speedup

Runs without OOM (~19 GB of 24). Epochs 89–93 s against ~90 s at batch 32:
identical, because the job is compute-bound during the unfrozen phase, not
waiting on batch assembly. QWK worse (+0.060). No reason to use it.

---

## 5. Negative and null results worth reporting

- **Face-pretrained encoder loses to ImageNet** (51.38 vs 53.14). Confounded —
  architecture and pretraining move together (§1).
- **Cross-dataset transfer fails.** DAiSEE-trained classifiers applied unchanged
  to an open student-engagement dataset: ROC-AUC 0.546, MCC 0.003 — chance.
- **Confusion is at chance in the deployed arm** (ROC-AUC 0.510, MCC −0.003)
  across 48 blendshape configurations plus CORAL, BiLSTM, Transformer and
  raw-landmark variants.
- **Regularisation does not rescue Frustration** (§4.1) — this null is what makes
  the multi-task claim defensible.

---

## 6. Claims made and withdrawn during this session

Recorded deliberately: both were single-seed results that did not replicate, and
the pattern is worth stating in the paper's methods section.

**Withdrawn — "short schedules substantially improve accuracy".** Single seeds at
8/12/20/40 epochs gave 56.67 / 56.45 / 55.27 / 53.14, a clean monotone trend. At
3 seeds the 8-epoch config gave **54.04 ±2.54** against 40 epochs' 53.14 ±1.24 —
a 0.9-point difference against ~2 points of noise, and the 8-epoch worst seed
(50.50) fell below the 40-epoch worst seed (51.46). The 56.67% was the top of a
wide distribution.

What survives: 8 epochs is *not worse* than 40 at **one fifth the compute**, and
it does improve mean QWK (+0.1041 → +0.1152). An efficiency result, not an
accuracy one.

**Withdrawn — "face cropping will help the facial dimensions".** Predicted from
the 4.8% face-area measurement; contradicted by §4.3.

**Methodological note for the paper:** with ±2.5-point seed variance, a monotone
ordering of four noisy points arises by chance roughly 4% of the time. Three of
those four points were single seeds compared against a 3-seed mean. Reporting
single-seed deep-learning comparisons on DAiSEE-scale data is not defensible, and
several numbers in the pre-existing results (`gpu_train_baseline`, 53.25%,
1 seed) inherit the same weakness.

---

## 7. Infrastructure changes made

| Change | Why |
|---|---|
| `--multitask` | Four ordinal heads on one shared encoder. All four dimensions label the same clips, so one run replaces four (~4× less compute) and yields the single model the served system wants. Selection on mean QWK, not mean accuracy — three dimensions are 79–95% single-class |
| `--face-crop` | `eager/face_crop.py`, opt-in, separate cache directory so uncropped runs stay reproducible |
| `--pool-train-val` | §4.4, with the guards described there |
| `eager/summarise_gpu_runs.py` | Collates both file shapes into one comparison table |
| cuDNN autotune + TF32 | Ampere fast path |
| `MAX_CACHE_THREADS` | The 12-thread cap protects ffmpeg; the cached path never opens a video |

### Bugs found and fixed

1. **UI ignored its own confidence gate.** `applyMultiDimRules` never read
   `msg.gate`, so the interface adapted on frames the server had flagged
   `defer` — while the explanation panel simultaneously labelled that same frame
   "needs confirmation".
2. **Bored + frustrated added *more* reading.** Boredom raised density
   independently of Frustration; held together (which DAiSEE's non-exclusive
   labels permit) a frustrated reader got extra content. Now
   `density = boredom × (1 − frustration)`.
3. **`pos_weight` collapsed all four dimensions** into one shared weight on the
   multi-task path.
4. **`best = {"val_accuracy": -1.0}`** — multi-task selects on QWK, whose range
   includes −1, so a run could finish and return a dict with no `test` key.
5. **`startWebcam` had no rejection handler**, and never stopped camera tracks on
   unmount — the recording indicator stayed lit after a condition ended.
6. **Shell: `echo "... (exit $?)"`** — the `$(date)` substitution resets `$?`, so
   a CUDA OOM was logged as `exit 0`. Every failure would have been invisible.
7. **Shell: `kill -0` on a zombie succeeds.** This container's PID 1 does not
   reap orphans, so a finished script stays as a zombie and a wait loop never
   exits. Cost 75 minutes of idle GPU.

Tests: **199 Python + 91 TypeScript**, all passing.

---

## 8. What is still missing

1. **The human-subject study.** Protocol ready (`user_study_protocol_15min.md`,
   revised — see its §2, two of four dimensions cannot drive an interface at all
   and the design now includes a yoked control).
2. **A second dataset.** EngageNet request drafted and still unsent
   (`docs/dataset_access_requests.md`).
3. **~10 points to SOTA on Engagement**, unclosed and probably not closable on
   5,358 clips.
