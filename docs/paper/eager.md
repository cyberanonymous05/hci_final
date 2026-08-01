# EAGER: Evidence-Attributed Gated Explainable Reasoning for Uncertainty-Aware Adaptive Interfaces

## Abstract
EAGER is an adaptive-interface reasoning mechanism in which per-modality evidential
uncertainty drives cross-attention fusion, the resulting attention weights serve as an
intrinsic (post-hoc-free) explanation, and a calibrated confidence gate applies interface
adaptation only above a threshold, deferring to the user otherwise. The same affect signal
drives four presentation surfaces, including a comfort-constrained AR spatial layer whose
adaptation is measured against published human-factors thresholds without a user study.

## 1. Introduction & Gap
Existing adaptive UIs adapt on uncalibrated confidence (Midas-touch adaptation), rely on
post-hoc XAI (SHAP/Grad-CAM) whose explanations are not guaranteed faithful, and treat
fusion, uncertainty, and explanation as three separate modules. EAGER unifies them.

## 2. Related Work
Affective/adaptive interfaces; evidential deep learning (Sensoy 2018); attention as
explanation debate; calibration (temperature scaling, ECE); faithfulness metrics
(deletion/insertion, comprehensiveness/sufficiency).

## 3. Method
Per-modality evidential encoders; **multiplicative reliability-gated** cross-attention
`a_m = normalize(r_m · softmax(score)_m)`; fused Dirichlet prediction and total uncertainty;
temperature-calibrated confidence gate; EDL loss with deep supervision. Full math per design
spec §2. The multiplicative gate (not an additive `log r_m` bias) is what makes suppression
of an uncertain modality exact: `r_m → 0 ⟹ a_m = 0` independent of the learned score.

## 4. Experimental Setup
Seven modalities: **face** (52 MediaPipe blendshapes) plus **gaze, blink, headpose**
(blendshape-channel subsets) from real DAiSEE video, and **typing, mouse, scroll**
(literature-grounded synthetic streams, label-conditioned — the declared limitation, as no
public dataset aligns behavioural input with facial affect).

Two data regimes, same pipeline:
- **Real DAiSEE** (`--real`): faces ingested from the official Train / Validation splits
  via MediaPipe (`eager/daisee_ingest.py`), so the reported split is DAiSEE's own, not a
  random cut. An ingestion report (clips used / dropped-no-face) is emitted for honesty.
- **Synthetic sanity check** (default): per-state mean-shifted synthetic faces, random
  70/30 split. Label-separable by construction — a *smoke test that the architecture
  trains and calibrates*, explicitly NOT a result (labelled "synthetic sanity check" in
  every table it appears in).

Temperature is fit on the validation split (a separate test split is future work).
Baselines: concat-MLP fusion, mean-attention fusion, single-modality.

## 5. Results
- **E1 classification** (acc/F1/AUROC) on held-out val.
- **E2 calibration:** temperature scaling of `log α` logits reduces ECE (0.378 → 0.000 on
  the synthetic fixture; EDL is characteristically under-confident, so temperature < 1
  sharpens). Report Brier and reliability diagrams.
- **E3 faithfulness:** EAGER intrinsic attribution vs post-hoc SHAP/Grad-CAM (deletion/
  insertion, comprehensiveness/sufficiency). *Deferred to Task 17 — needs the post-hoc
  baselines; the faithfulness metric machinery is implemented and unit-tested.*
- **E4 gate regret sweep** on calibrated confidence. On the perfectly-separable synthetic
  fixture the classifier makes no validation errors, so the cost-optimal τ is degenerate
  (always-apply); the sweep becomes informative only on harder data (real DAiSEE, Task 17).
- **E5 ablations** (remove reliability gating, deep supervision, calibration): runner
  support present; full table deferred.
- **E6 mechanism demonstration (money figure):** forcing any single modality to maximum
  uncertainty drives its attribution to exactly 0 (`robustness.json`: face/typing/mouse all
  0.25–0.48 → 0.0). Framed honestly as a demonstration of the *fusion suppression
  guarantee*, not a claim about encoders spontaneously raising uncertainty under natural
  input corruption — that stronger claim requires corruption-trained encoders and is future
  work.

## 5b. AR Spatial Adaptation Layer

EAGER's affect state drives a fourth presentation surface: an `immersive-ar` layer
(WebXR, with a mandatory non-XR fallback) sharing the *same* WebSocket state and the same
declarative-rules pattern as the 2D dashboard and the evidence panel. This adds a **new
evaluable axis** — AR adaptation happens in a space where human perceptual limits are
standardised (vergence–accommodation comfort, angular size, slew rate, motion-to-photon
latency), so it can be measured against published human-factors thresholds *without a user
study*.

- **Affect → spatial mapping** (contribution 5): state sets anchoring mode, depth, angular
  size, panel count, opacity, motion damping. A stated design heuristic, not learned — the
  AR analogue of the cognitive-state mapper. EAGER's four states alias onto spatial-intent
  names; `confused`/`frustrated` are deliberately kept distinct (opposite spatial
  treatment) rather than collapsed.
- **Comfort-constrained controller** (contribution 6): every proposed spatial change is
  clamped to a published comfort envelope (absolute depth/angular-size clamps, then
  per-frame slew limits) before it is applied; every clamp event is counted. The AR
  analogue of SP1 hysteresis, and measurable. TS runtime and Python eval harness are pinned
  to identical behaviour by a golden-vector parity test.
- **AR system evaluation** (contribution 7): reported as distributions, not point
  estimates. On a 10 000-frame replay (seed 42), the envelope held on **every** arm
  (realistic / adversarial / no-hysteresis); max depth step = 0.015 m and max lateral step
  = 0.9° hit the slew bound *exactly* (bound demonstrated, not merely achieved); comfort-
  violation rate 0.31 (realistic) vs 0.005 (adversarial-alternation) vs 0.38 (no-
  hysteresis, isolating the dwell filter's contribution); adaptation-controller cost p99 =
  0.0022 ms ≈ **0.0002 of the 90 Hz frame budget**.

**AR scope caveats (stated, not buried):** no AR user study — no claim AR adaptation
improves comprehension, workload, or presence; no SLAM/tracking contribution (poses come
from WebXR; we measure our content's stability under the platform's tracking, and use
synthetic tracking noise as a labelled placeholder for a real device capture); no claim AR
beats the 2D surface — they are two surfaces driven by one affect signal, and comparing
them on user benefit needs participants.

## 6. Limitations
Behavioral modalities synthetic pending user study; no human evaluation of adaptation
benefit (future work); DAiSEE-only cognitive states; metrics on separable synthetic fixture
(real-data evaluation is Task 17); E6 demonstrates the fusion suppression guarantee rather
than learned encoder robustness to natural corruption; temperature fit on the validation
split (no separate test split yet). AR: mapping is an unvalidated heuristic; anchor jitter
is synthetic and device-agnostic; all AR claims are system-performance, not user-benefit.

## 7. Contributions
(1) uncertainty-inverse evidential fusion; (2) intrinsic faithful attribution; (3)
calibrated gating with regret analysis; (4) open reproducible artifact; (5) affect →
spatial AR presentation mapping; (6) comfort-constrained AR adaptation controller with
counted violations; (7) AR system evaluation (frame-timing, comfort-violation, slew-bound,
anchor-stability distributions) — all without participants.
