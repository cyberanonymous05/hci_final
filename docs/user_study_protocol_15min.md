# 15-Minute Session Protocol

A compressed variant of `user_study_protocol.md`, designed so a full
three-condition within-subjects session fits in **15 minutes per participant**.
The long-form protocol runs 60-75 minutes, which is the main barrier to
recruitment; this version trades statistical power per participant for a much
larger achievable N.

Everything here is a real tradeoff, not a free lunch. Section 6 states what is
lost and what has to change to compensate.

---

## 1. Time budget

| # | Segment | Minutes | Cumulative |
|---|---|---|---|
| 1 | Consent, webcam setup, face-tracking check | 2:00 | 2:00 |
| 2 | Condition A: task | 3:00 | 5:00 |
| 3 | Condition A: micro-questionnaire | 0:40 | 5:40 |
| 4 | Condition B: task | 3:00 | 8:40 |
| 5 | Condition B: micro-questionnaire | 0:40 | 9:20 |
| 6 | Condition C: task | 3:00 | 12:20 |
| 7 | Condition C: micro-questionnaire | 0:40 | 13:00 |
| 8 | Final preference + free text | 1:00 | 14:00 |
| 9 | Debrief buffer | 1:00 | 15:00 |

No inter-condition washout. Order is Latin-square counterbalanced across
participants, which is what actually controls carryover; a 5-minute washout
mostly buys fatigue.

## 2. Design

Unchanged from the long protocol: within-subjects, three conditions (Static /
Adaptive-2D / Adaptive-AR), Latin-square counterbalanced.

**Task content must differ across conditions in this variant.** With a 3-minute
task the ceiling effect from re-reading identical content would dominate, so
prepare three matched passages of equal length and comparable readability
(target within ±5 Flesch-Reading-Ease points), each with 4 comprehension
questions. Rotate passage assignment independently of condition order so passage
difficulty cannot confound with condition.

## 3. Instruments -- validated short forms

The full batteries do not fit. Each substitution below is a published short form
with reported correlation to its parent instrument; ad-hoc item-dropping is not
used.

**Usability -- UMUX-Lite (2 items), replacing SUS (10 items).**
> 1. This system's capabilities meet my requirements. (1-7)
> 2. This system is easy to use. (1-7)

Lewis, Utesch & Maher (2013) report UMUX-Lite correlating r ≈ 0.83 with SUS, with
a published regression for expressing scores on the familiar 0-100 SUS scale.
Report the converted score, and say plainly in the paper that it is a UMUX-Lite
estimate of SUS, not an administered SUS.

**Workload -- NASA-TLX, 3 of 6 subscales (raw, unweighted).**
Retain **Mental Demand**, **Effort**, **Frustration**; drop Physical Demand,
Temporal Demand, Performance. Physical demand is near-floor for a seated reading
task, and this is a workload-comparison question rather than an absolute-workload
question. Report as "raw TLX, 3-subscale subset", never as NASA-TLX.

**Trust -- Jian, Bisantz & Drury (2000), 3 items.**
> - I am confident in the system. (1-7)
> - The system is deceptive. (1-7, reverse-scored)
> - I can rely on the system to behave as intended. (1-7)

The first two carry the most weight in the original scale's validation; the third
covers the reliance facet.

**Preference -- unchanged.** Forced choice across the three conditions plus one
free-text "why".

**Automatically logged, zero participant time** (`web/src/study/studyLogger.ts`):
task completion time, comprehension error rate, adaptation-change events,
explanation-panel views.

## 4. Micro-questionnaire (40 seconds)

Eight 7-point items on a single screen, no scrolling, presented immediately after
each condition:

| # | Item | Construct |
|---|---|---|
| 1 | Capabilities meet my requirements | UMUX-Lite |
| 2 | Easy to use | UMUX-Lite |
| 3 | Mentally demanding | TLX |
| 4 | Had to work hard | TLX |
| 5 | Felt frustrated | TLX |
| 6 | Confident in the system | Trust |
| 7 | System is deceptive (R) | Trust |
| 8 | Can rely on it to behave as intended | Trust |

Piloting target: median completion under 40 s. If pilots exceed 50 s, drop item 8
before shortening the task -- task time is what protects the completion-time and
error-rate measures.

## 5. Analysis plan

Pre-specified, unchanged in structure from the long protocol: repeated-measures
ANOVA (Friedman where normality fails) on each of converted-SUS, 3-subscale raw
TLX, trust composite, completion time, and error rate; targeted Adaptive-2D vs
Adaptive-AR contrasts for the AR-specific questions; correlation of
explanation-panel engagement against the trust composite.

## 6. What this costs

State these in the paper's limitations rather than leaving a reviewer to infer
them.

- **Shorter tasks mean noisier per-participant estimates.** Completion time over
  3 minutes has a lower signal-to-noise ratio than over 10, and 4 comprehension
  items give a coarse error rate (0, .25, .50, .75, 1.0).
- **N must rise to compensate.** The long protocol targets N=18 for f=0.25 at
  α=.05, power=.80. Plan **N=30** here, and treat even that as provisional until
  pilot variance is measured -- the point of the compression is that N=30 at 15
  minutes is 7.5 hours of sessions, against 18 participants at 70 minutes being
  21 hours.
- **UMUX-Lite is an estimate of SUS, not SUS.** Do not report a "SUS score"
  without qualification.
- **The 3-subscale TLX subset is not NASA-TLX** and its totals are not comparable
  to published full-TLX values.
- **No washout period**, so carryover is controlled only by counterbalancing.
  With three conditions and Latin-square assignment this is standard, but it is
  weaker than counterbalancing plus washout.

## 7. Prerequisites, unchanged

- **Informed consent and IRB/ethics approval before any session.** This document
  is not ethics clearance.
- Screen out participants who cannot be reliably face-tracked; the 2-minute setup
  block exists for this check.
- Run 2-3 pilot sessions before live data collection, specifically to verify the
  40-second questionnaire target and the three passages' difficulty match.
