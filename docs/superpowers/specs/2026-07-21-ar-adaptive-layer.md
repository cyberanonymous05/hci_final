# AR Affect-Adaptive Layer — Design Spec

**Date:** 2026-07-21
**Type:** System extension to the affect-adaptive UI (SP1) + EAGER
**Status:** Draft

## 1. Why AR, and what it actually buys the paper

The 2D dashboard (SP1) already demonstrates affect-driven adaptation. AR is not a
cosmetic reskin of it — it adds a **new evaluable axis**. In 2D, "adaptation" is a
style swap with no physical constraint. In AR, adaptation happens in a space where
human perceptual limits are quantified and standardised: vergence–accommodation
comfort zones, angular size, slew rate, anchor stability, and motion-to-photon
latency. That means AR adaptation can be **measured against published human-factors
thresholds** without running a user study.

This matters directly for the quantitative story. See §5.

### Contributions added
5. An affect → **spatial** presentation mapping: affect state drives anchoring mode,
   depth, angular size, panel count, opacity, and motion damping of AR content.
6. A **comfort-constrained** adaptation controller: every proposed spatial change is
   clamped to published comfort envelopes before it is applied, and violations are
   counted. This is the AR analogue of SP1's hysteresis, and it is measurable.
7. AR system evaluation: frame-timing distribution, anchor stability, comfort-violation
   rate, and adaptation smoothness — all reported as distributions, not point estimates.

### Explicitly out of scope
- **No AR user study.** No claim that AR adaptation improves comprehension, task
  performance, presence, or workload. Those require participants.
- **No SLAM/tracking contribution.** Anchor poses come from WebXR; we measure stability
  of *our content under* the platform's tracking, not the tracking itself.
- **No claim that AR is better than the 2D dashboard.** They are two surfaces driven by
  the same affect signal. Comparing them on user benefit needs a study.
- No hand tracking, no gaze-contingent rendering (both need hardware we can't assume).

## 2. Architecture

AR is a **fourth presentation surface**, not a fork. It consumes the same affect state
from the same WebSocket, and the same declarative-rules pattern.

```
                      ┌─ web/           2D dashboard  (SP1)
server/ ── affect ────┼─ web/src/eager/ evidence panel (EAGER)
  state over WS       └─ web/src/ar/    AR spatial layer  ← new
```

New components:

- `web/src/ar/arRules.json` — declarative affect → spatial presentation config.
  Shared verbatim with the Python eval harness, mirroring how `rules.json` is shared
  with the 2D simulation.
- `web/src/ar/arRuleEngine.ts` — applies rules, then **clamps** to the comfort envelope
  and **slew-limits** transitions. Pure functions, no WebXR dependency, fully testable.
- `web/src/ar/arSession.ts` — WebXR `immersive-ar` session lifecycle, with an explicit
  non-XR fallback path so the demo runs on a laptop.
- `web/src/ar/arMetrics.ts` — frame-timing and anchor-stability instrumentation.
- `ar/` (Python) — offline evaluation harness reading the same `arRules.json`.

### Data flow — live AR
```
webcam → WS → affect state → arRuleEngine (rules → clamp → slew-limit)
      → ARPresentation → WebXR render loop → arMetrics samples every frame
```

### Data flow — offline AR eval
```
state sequence (replayed) → arRuleEngine (same code path, Python mirror)
      → per-frame presentation → comfort/smoothness/stability metrics → results/ar/
```

## 3. Affect → spatial mapping

Same three SP1 states plus `unknown`. Design rationale per state:

| State | Spatial intent | Depth | Angular size | Panels | Opacity | Damping |
|---|---|---|---|---|---|---|
| `frustration` | Reduce load, pull content closer to a single calm focal plane | near-mid | larger | fewest | high | heavy |
| `boredom` | Increase stimulation, spread content into periphery | mid | smaller | most | mid | light |
| `focus` | Do not disturb; park content out of the central field | far | smaller | few | low | heavy |
| `unknown` | Neutral resting configuration | mid | mid | mid | mid | medium |

This mapping is a **stated design heuristic**, exactly like SP1's cognitive-state mapper.
It is not learned and not validated against user outcomes. The paper must say so.

### Comfort envelope (the constraint layer)

Rule output is a *request*. The controller clamps it before it becomes a presentation.
Envelope parameters are configurable; defaults are drawn from stereoscopic-comfort and
AR-legibility literature and are cited in the paper, not invented here:

- **Depth**: clamped to `[z_min, z_max]` metres. Content closer than `z_min` sits in the
  region where vergence–accommodation conflict is most severe.
- **Angular size**: clamped to a minimum subtended angle so text stays legible at depth.
  Because angular size and depth interact, the clamp is applied to the *resulting*
  angular size, not the requested one.
- **Slew rate**: per-frame change in depth and lateral position is capped. Large
  instantaneous jumps of world-locked content are a known discomfort source.
- **Transition dwell**: reuses SP1's `Hysteresis` so state flicker cannot drive spatial
  flicker.

Every clamp event is **counted and reported**. A high violation rate is not hidden — it
is evidence about how aggressive the raw mapping is, which is itself a finding.

## 4. Anchoring

Three modes, selected by state:
- `world` — anchored to a detected surface. Most stable, least intrusive. Used for `focus`.
- `body` — anchored to torso, follows the user with lag. Used for `boredom`.
- `head` — head-locked. Reserved for `frustration` help/summary content only, and
  slew-limited hard, because head-locked content is the most discomfort-prone mode.

## 5. Evaluation protocol — the quantitative section

**Read this before writing any numbers into the paper.**

AR contributes metrics that can legitimately be strong, because they measure *system
performance against engineering thresholds*, not *classification of a hard latent
construct*. This is the honest way to get good numbers: report the things that are
genuinely good, rather than inflating the things that aren't.

### 5.1 What AR can legitimately report well

| Metric | Definition | Why it can be strong |
|---|---|---|
| Frame time p50 / p95 / p99 | ms per rendered frame | The adaptation controller is arithmetic on a handful of floats; it should be far below the frame budget |
| Frame budget compliance | % frames under 11.1 ms (90 Hz) | Directly comparable to the platform target |
| Dropped-frame ratio | frames exceeding 2× budget | Standard XR reporting |
| Adaptation overhead | ms added per frame by the rule engine | Isolatable by A/B running the loop with the controller disabled |
| Comfort-violation rate | % frames where raw rule output needed clamping | Quantifies what the constraint layer is doing |
| Anchor jitter | RMS positional deviation of a static anchor | Measures our content's stability |
| Transition smoothness | max per-frame depth/lateral delta after slew limiting | Should be bounded by construction; verifies the controller |

These are **real, reproducible, and reportable**. Frame-timing and overhead numbers in
particular are expected to look good on the merits, because the controller is cheap.

### 5.2 What AR does NOT fix

AR adds no information to the affect classifier. It does not improve FER2013 accuracy,
Aff-Wild2 CCC, or EAGER's state accuracy. Those numbers are what they are.

Specifically, three traps to avoid:

1. **Do not report accuracy on label-conditioned synthetic data as a headline result.**
   `eager/synth.py` generates behaviour streams *from the true label*, and
   `eager/daisee.py::synth_face_dataset` applies a per-state mean shift. A classifier
   will score near-ceiling on that, and the number means nothing — it measures whether
   the generator is separable, not whether the model works. It is valid as a
   *smoke test that the architecture trains*. It is not a result. Label it
   "synthetic sanity check" in any table it appears in.

2. **Do not present frame rate as evidence of affect-recognition quality.** Reviewers at
   *Sensors* / *IEEE Access* read these tables carefully and the conflation is obvious.

3. **Do not compare against published FER2013 baselines without matching their input.**
   Published FER2013 numbers use raw 48×48 pixels; this pipeline uses MediaPipe
   blendshapes, which degrade badly at that resolution. A landmark-based pipeline
   scoring below a pixel CNN on FER2013 is the *expected* result and should be reported
   as such, with the CNN fallback as the like-for-like comparison.

### 5.3 Reporting format
- All timing metrics as full distributions (p50/p95/p99 + histogram figure), never a
  bare mean. Means hide the tail, and the tail is what users feel.
- Hardware, browser, and XR runtime versions stated for every timing table.
- Fixed seed, documented replay sequence, config in YAML.
- Controller-disabled baseline run alongside every controller-enabled run.

## 6. Testing

- `arRuleEngine`: rule lookup, clamp correctness at each envelope boundary, slew-rate
  bound holds under adversarial input sequences, determinism.
- `arMetrics`: percentile computation against known fixtures, jitter/drift on synthetic
  pose sequences with known ground-truth deviation.
- `arSession`: fallback path when `navigator.xr` is absent.
- Python `ar/`: parity test asserting the Python mirror and the TS engine produce
  identical output for the same input sequence — the shared-rules contract.

## 7. Build order

1. `arRules.json` + `arRuleEngine.ts` + tests (no WebXR needed).
2. `arMetrics.ts` + tests.
3. `arSession.ts` + fallback.
4. Python `ar/` harness + TS/Python parity test.
5. Run eval, write `results/ar/`.
6. Paper section with distributions and the honesty caveats from §5.2.

## 8. Known risks

- WebXR `immersive-ar` availability varies by device; the fallback path is mandatory,
  not optional.
- Anchor stability is dominated by the platform's tracking, so absolute jitter numbers
  are device-specific. Report device explicitly and treat cross-device comparison as
  out of scope.
- The affect → spatial mapping is a heuristic with no ground truth. Same weak point as
  SP1's cognitive-state mapper, stated openly rather than buried.
