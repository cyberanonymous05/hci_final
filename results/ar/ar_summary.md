# AR Adaptive Layer — Simulation Results

Generated: 2026-07-21T18:16:46Z

> **Scope.** These are *system* results: they characterise the adaptation
> controller's correctness and cost. They say nothing about whether AR
> adaptation benefits users — that requires a study with participants, which
> this work does not have.

## Controller behaviour by arm

| Arm | Frames | Transitions | Comfort violation rate | Max depth step (m) | Max lateral step (deg) | Envelope held |
|---|---|---|---|---|---|---|
| realistic | 10000 | 55 | 0.3135 | 0.015000 | 0.900000 | yes |
| adversarial | 10000 | 0 | 0.0050 | 0.015000 | 0.900000 | yes |
| no_hysteresis | 10000 | 95 | 0.3818 | 0.015000 | 0.900000 | yes |

## Controller cost per frame

Adaptation-controller time only; excludes rendering. State the machine and
Python version alongside this table in the paper.

| Arm | p50 (ms) | p95 (ms) | p99 (ms) | p99 as fraction of 90 Hz budget |
|---|---|---|---|---|
| realistic | 0.00150 | 0.00196 | 0.00350 | 0.00032 |
| adversarial | 0.00146 | 0.00183 | 0.00325 | 0.00029 |
| no_hysteresis | 0.00154 | 0.00196 | 0.00367 | 0.00033 |

## Anchor stability (synthetic)

- Samples: 10000
- Jitter RMS: 2.609 mm
- Drift: 3.914 mm
- Max deviation: 6.840 mm

**Synthetic tracking noise, sigma=1.5 mm per axis. Placeholder for a real device capture; NOT a measurement of any physical headset.**

## How to read these numbers

- **Comfort violation rate** is how often the raw rule output had to be
  constrained. It is a property of the rule table, not a defect: a rate near
  zero would mean the envelope is never binding and the rules are timid.
- **Max depth/lateral step** should equal the configured slew limit exactly on
  the adversarial arm. That is the bound being demonstrated, not achieved.
- **Controller cost** is expected to be a small fraction of the frame budget.
  This is a cheap-arithmetic result, and should be presented as such rather
  than as evidence about affect-recognition quality.
