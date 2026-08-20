# 15-Minute Session Protocol

A compressed variant of `user_study_protocol.md`, designed so a full
three-condition within-subjects session fits in **15 minutes per participant**.
The long-form protocol runs 60-75 minutes, which is the main barrier to
recruitment; this version trades statistical power per participant for a much
larger achievable N.

Everything here is a real tradeoff, not a free lunch. Section 8 states what is
lost and what has to change to compensate.

**Read section 2 first.** Which estimator serves which dimension decides what
this study can and cannot claim, and it is not the same for all four.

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

## 2. What the estimators can actually drive

Measured on DAiSEE Test. The system serves each dimension from whichever of its two estimators actually
measures it. Neither model is deployed wholesale, because neither wins on all
four (`results/eager/per_class_analysis.json`,
`results/eager/deep_binary_metrics.json`):

| Dimension | blendshape AUC | deep AUC | **served by** | MCC (deployed) | usable? |
|---|---|---|---|---|---|
| Engagement | **0.722** | 0.579 | blendshape | +0.154 | **yes** |
| Boredom | **0.637** | 0.560 | blendshape | +0.135 | marginal |
| Confusion | 0.510 | **0.687** | deep | +0.161 | **yes** |
| Frustration | 0.528 | **0.741** | deep | +0.157 | **yes** |

An earlier revision of this document disabled Confusion and Frustration because
the blendshape models put them at chance (MCC −0.003 and +0.062, firing on 3-4%
of clips). The deep multi-task arm reverses that ordering on exactly those two
dimensions, so all four now clear `MIN_AUC_TO_DRIVE_ADAPTATION = 0.60` and all
four may drive the interface.

Two properties of the deep arm that the protocol depends on:

1. **Its operating threshold is not 0.5.** A head trained on 78%-single-class
   data puts nearly all its mass below 0.5 -- at 0.5 the Frustration output fires
   on 0.0% of clips while still ranking them well (AUC 0.741). Thresholds are
   selected on Validation by macro-F1 (Confusion 0.33, Frustration 0.20) and
   stored in `results/eager/deep_binary_thresholded.json`. Test was evaluated
   once, after selection.

2. **It is a windowed estimate.** The encoder consumes 32 frames (~3.2 s at
   10 fps), so Confusion and Frustration cannot adapt during the first ~3 s of a
   task, and refresh once per second (GPU) or per window (CPU). Engagement and
   Boredom remain per-frame. Mention this in the debrief if a participant asks
   why the page reacts to some things faster than others.

**MCC ~0.16 is real but modest.** These adaptations will be right meaningfully
more often than chance, not reliably. That is precisely why the yoked control in
§3 is not optional.

**If the deep checkpoint is absent** (it is 50 MB and gitignored) the server
degrades to blendshape-only and `/health` reports `deep_arm: false`, with
Confusion and Frustration dropping out of `adapting_dimensions`. **Record
`/health` at the start of every session** -- a session run without the deep arm
is a different experiment from one run with it, and the two must not be pooled.

## 3. Design

Within-subjects, **three conditions**, Latin-square counterbalanced:

| Condition | Interface | Purpose |
|---|---|---|
| **Static** | No adaptation | Floor |
| **Adaptive** | Driven by the live Engagement estimate | The claim |
| **Yoked** | Same adaptations, same frequency, **replayed from a different participant's session** | Isolates the claim |

The Yoked condition is not optional padding. Static vs Adaptive confounds two
things: that the interface *changed*, and that it changed *for this user at the
right moment*. A yoked control fires the identical adaptations, at the identical
rate, driven by someone else's affect trace -- so any Adaptive-over-Yoked
difference is attributable to the adaptation being correctly timed, which is the
entire hypothesis. Adaptive vs Static alone cannot separate them, and with an
Engagement estimator at ROC-AUC 0.722 rather than 0.95 the distinction is exactly
where the result will live.

**Implemented.** `?condition=yoked`. `AdaptiveCondition` records the sequence of
interface states it actually held (`web/src/study/yokedTrace.ts`, threshold
crossings only, not every frame) and stores it; `YokedCondition` replays that
trace stepwise against elapsed task time. The first participant in each Latin
square supplies the trace for the next, so run an Adaptive session on the
machine before its first Yoked one -- the condition refuses to run rather than
synthesise a trace, because a synthetic trace is not a control.

The yoked participant's camera still runs, their permission prompt still
appears, and their own affect is still logged. Only the adaptation comes from
elsewhere; a participant able to tell the conditions apart would be responding to
that difference rather than to timing.

**AR is dropped from the 15-minute variant.** Static / Adaptive / Yoked answers
"does adaptation help"; adding Adaptive-AR answers a different question and does
not fit alongside the control that makes the first question answerable. Run AR as
a separate study, or use the 60-75 minute protocol.

**Task content must differ across conditions in this variant.** With a 3-minute
task the ceiling effect from re-reading identical content would dominate, so
prepare three matched passages of equal length and comparable readability
(target within ±5 Flesch-Reading-Ease points), each with 4 comprehension
questions. Rotate passage assignment independently of condition order so passage
difficulty cannot confound with condition.

Three such passages already exist: the lessons in
`web/src/learn/courseContent.ts` (Growth by Accident / Rules Without a Designer /
The Moment Everything Connects) are matched in structure -- three sections and
three questions each -- and were written for this purpose. Verify their
Flesch scores against each other before use; matched *structure* is not matched
*difficulty*.

## 4. Which adaptations are live

The interface exposes six axes (`web/src/multiDimRules.ts`), each mapped to the
estimator that serves its driving dimension per §2:

| Axis | Driven by | Estimator | Live? |
|---|---|---|---|
| salience | 1 − Engagement | blendshape, per frame | **yes** |
| density | Boredom, attenuated by Frustration | blendshape / deep | **yes** |
| refresh | Boredom | blendshape, per frame | **yes** |
| scaffolding | Confusion | deep, per 3.2 s window | **yes** |
| condense | Frustration | deep, per 3.2 s window | **yes** |
| pace | Frustration | deep, per 3.2 s window | **yes** |

All six are live under the hybrid described in §2. Note that `density` is the one
axis with a mixed provenance: Boredom raises it from the blendshape arm while
Frustration attenuates it from the deep arm, so a bored-and-frustrated reader is
not handed extra material.

The confidence gate stays on. When the server returns `gate: "defer"` the
interface holds at its unadapted defaults -- that behaviour is now enforced in
`applyMultiDimRules` and should be described to participants in the debrief, not
hidden.

## 5. Instruments -- validated short forms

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

## 6. Micro-questionnaire (40 seconds)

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

## 7. Analysis plan

Pre-specified: repeated-measures ANOVA (Friedman where normality fails) on each
of converted-SUS, 3-subscale raw TLX, trust composite, completion time, and error
rate.

**The pre-registered primary contrast is Adaptive vs Yoked, not Adaptive vs
Static.** Adaptive-over-Static is reported too, but it is the weaker test: it
cannot separate "the interface adapted to me" from "the interface changed". Fix
this ordering before collecting data, or the temptation afterwards is to report
whichever contrast came out significant.

Secondary: correlation of explanation-panel engagement against the trust
composite.

**Estimator vs self-report.** Each condition's export carries `affect` -- the
mean and peak of every dimension's reading over that condition
(`StudyLogger.logAffect`) -- and the micro-questionnaire asks "felt frustrated"
after the same condition. Correlate them across all 90 condition-sessions.

This is worth stating as a planned analysis rather than a bonus: every other
validation in this project is against DAiSEE's annotator labels, which were
assigned by people watching video, not by the people who were feeling it. A
correlation against live self-report is a different kind of evidence, and it is
free -- both sides are already collected, in all three conditions, because the
question is about the estimator rather than the adaptation.

**State the expected effect size honestly in advance.** With an Engagement
estimator at ROC-AUC 0.722, a meaningful fraction of adaptations fire at the
wrong moment even in the Adaptive condition, which attenuates any true effect
toward the Yoked condition. A null on the primary contrast is a plausible and
publishable outcome, and is far more informative when it was predicted than when
it is explained afterwards.

## 8. What this costs

State these in the paper's limitations rather than leaving a reviewer to infer
them.

- **The study tests Engagement-driven adaptation only.** Two of the four
  dimensions the framework estimates cannot drive anything, because their
  estimators are at chance (§2). The paper's system contribution covers four
  dimensions; its *evaluated* contribution covers one. Say so in the same
  paragraph, not in different sections.
- **A null on Adaptive vs Yoked is the modal outcome, not a failure.** At
  ROC-AUC 0.722 the Adaptive condition is a noisy version of the ideal, and the
  study is powered to detect a moderate effect, not a small one.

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

## 9. Prerequisites

- **Informed consent and IRB/ethics approval before any session.** This document
  is not ethics clearance.
- Screen out participants who cannot be reliably face-tracked. **Implemented** as
  `web/src/study/SetupCheck.tsx`, which runs before every session: it requires 3
  seconds of continuous tracking, reports whether the model server is up, and
  reports whether the deep arm loaded. An untracked participant yields a session
  where the interface never adapts, which is indistinguishable in the data from
  adaptation not helping.
- The check's `/health` reading is written into every exported session as
  `serverHealthAtStart`, so a session run without the deep arm can be identified
  afterwards rather than silently pooled.
- Run 2-3 pilot sessions before live data collection, specifically to verify the
  40-second questionnaire target and the three passages' difficulty match.
