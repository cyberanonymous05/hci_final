# User Study Protocol: Static vs. Adaptive vs. Adaptive-AR Interfaces

Status: **design document, not yet executed.** No human-subjects data exists for
this study. Everything below is ready to run with real participants; nothing here
should be cited as a completed evaluation.

## 1. Research questions

- **RQ1**: Does an interface that adapts to a user's real-time detected
  engagement/boredom/confusion/frustration improve task performance (completion
  time, error rate) relative to a static interface?
- **RQ2**: Does presenting the adaptation in AR (vs. a 2D dashboard) change
  perceived usability, workload, or trust?
- **RQ3**: Does showing *why* the interface adapted (the explanation panel) affect
  trust and preference, independent of task performance?

## 2. Design

- **Within-subjects, 3 conditions**, counterbalanced with a Latin square (6 orders
  for 3 conditions) to control for order/learning effects:
  1. **Static** — fixed interface, no sensing (`?condition=static`)
  2. **Adaptive 2D** — real-time 4-dimension sensing, dashboard adapts
     (`?condition=adaptive-2d`)
  3. **Adaptive AR** — same sensing, AR presentation (headset if available, 2D
     projection fallback otherwise) (`?condition=adaptive-ar`)
- Each participant completes the **same reading-comprehension task**
  (`web/src/study/taskContent.ts`) three times, once per condition, with
  **content held constant** — only the interface differs. (If task-repetition
  effects are a concern, prepare two counterbalanced content sets before running;
  the current build ships one.)
- Between conditions: a 5-minute washout + the post-condition questionnaire
  battery (Section 4).

## 3. Participants

- Target **N=18** minimum (6 per Latin-square order) for a repeated-measures
  design with medium expected effect size (f=0.25) at α=.05, power=.80 per
  standard RM-ANOVA tables (G*Power: within-factors ANOVA, 3 measurements,
  correlation among repeated measures ≈0.5) — treat as a starting point and
  re-run a proper power analysis once pilot variance estimates exist.
- Recruit participants comfortable with a webcam-facing task; screen out anyone
  who cannot be reliably face-tracked (glasses glare, very low light, etc. — the
  underlying model's failure modes) during a 2-minute calibration check before
  the main session.
- **Obtain informed consent and IRB/ethics approval before running any
  sessions** — this protocol does not constitute ethics clearance.

## 4. Measures

All three collected **after every condition** (i.e., 3x per participant):

- **SUS (System Usability Scale)** — standard 10-item, 5-point Likert
  instrument (Brooke, 1996). Items alternate positive/negative phrasing; score
  per Brooke's formula (0–100 scale).
- **NASA-TLX** — standard 6-subscale instrument (Mental Demand, Physical
  Demand, Temporal Demand, Performance, Effort, Frustration), 21-point scales.
  Use the raw (unweighted) TLX unless pairwise-comparison weighting is feasible
  in your session time budget.
- **Trust** — Jian, Bisantz & Drury (2000) trust-in-automation scale (12 items,
  7-point Likert) or a shortened 5-item subset if session time is tight; include
  at least the "I am confident in the system" and "The system is deceptive"
  (reverse-scored) items, which carry the most weight in that scale's validation.
- **Preference** — single forced-choice + free text after all three conditions:
  "Which interface did you prefer overall, and why?"

Automatically logged per condition (no participant action needed —
`web/src/study/studyLogger.ts`):
- **Task completion time** (seconds, task-start to task-end)
- **Error rate** (fraction of comprehension questions answered incorrectly)
- Full adaptation-event timeline (for post-hoc analysis of *when* adaptations
  fired relative to errors/slowdowns)

## 5. Procedure (per participant, ~45–60 min)

1. Consent + brief demographic questionnaire.
2. Webcam calibration check (confirm face detection works in the room's
   lighting).
3. For each of the 3 conditions (in the participant's assigned Latin-square
   order):
   a. Brief the participant only on how to interact (click through
      sections/questions) — **do not explain the adaptation mechanism** before
      the Adaptive/Adaptive-AR conditions, so their SUS/trust responses reflect
      genuine first-contact experience, not a primed one.
   b. Run the task via `StudyApp` at
      `http://localhost:5173/?study&condition=<condition>&pid=<participant_id>`.
   c. Immediately after: SUS + NASA-TLX + trust questionnaires for that
      condition.
   d. 5-minute break.
4. After all 3 conditions: preference question + debrief (now explain the
   adaptation mechanism and explanation panel; ask if it changed their sense of
   the system, an open question worth a few minutes of unstructured discussion).
5. Export each condition's JSON log (the "Download results" button in
   `StudyApp`) and archive alongside the questionnaire responses, keyed by
   `participant_id`.

## 6. Analysis plan

- **RQ1**: repeated-measures ANOVA (or Friedman test if normality fails) on
  completion time and error rate across the 3 conditions; post-hoc pairwise
  (Bonferroni-corrected) if the omnibus test is significant.
- **RQ2**: RM-ANOVA on SUS and each NASA-TLX subscale between Adaptive-2D and
  Adaptive-AR specifically (Static is the performance baseline, not the AR
  comparison of interest here).
- **RQ3**: correlate trust-scale score with whether the explanation panel was
  actually opened/viewed (`explanation_viewed` events in the log) — did
  participants who engaged with the explanation trust the system more,
  controlling for condition?
- Report effect sizes (partial η² or Cohen's d) alongside p-values; with
  N=18 the study is powered for medium effects only — say so explicitly if
  smaller effects are found non-significant, rather than claiming a null result.

## 7. Apparatus (already built, this session)

- Server: `server/multitask_app.py` (real-time inference: 4 calibrated
  LightGBM per-dimension models + SHAP explainability, `~ws://localhost:8000/ws`)
- Frontend: `web/src/study/StudyApp.tsx` and the three condition components
  (`StaticCondition.tsx`, `AdaptiveCondition.tsx`, `AdaptiveARCondition.tsx`)
- To run: `uvicorn server.multitask_app:app --port 8000` and
  `cd web && npm run dev`, then navigate to the URL in Section 5 step 3b.

## 8. What this protocol does NOT cover

- It has not been piloted. Run at least 2–3 pilot sessions before the real
  study to catch timing/comprehension issues in the task content and confirm
  the ~45–60 min estimate.
- It assumes a lab or moderated-remote setting (someone present to handle
  webcam/lighting issues); an unmoderated remote deployment would need
  additional tooling not built here (recording consent flow, automated
  face-detection quality gating before the task starts).
- No content-repetition control: running the identical task 3x within one
  session risks a practice/fatigue confound on completion time specifically.
  If that's a concern for your reviewers, build a second content set
  (`taskContent2.ts` following the same `SECTIONS`/`QUESTIONS` shape) and
  counterbalance content-set × condition before running.
