# Real Closed-Loop AR Results

Generated: 2026-07-22T22:17:17Z

> Extends the synthetic-only results in ar_summary.md: the AR state sequence here
> is driven by the real-DAiSEE-trained EAGER model (eager/run_real_honest.py) on
> its actual Test-split predictions, not a scripted sequence. Still a system-level
> result, not a user study.

## Affect model driving this run

- Test accuracy: 0.781 (macro-F1 0.260 -- see EAGER real-data results)
- Gate threshold tau (selected on Validation, never Test): 0.80
- Fraction of Test predictions deferred to 'unknown' by the gate: 0.874

## Controller behaviour by arm

| Arm | Frames | Transitions | Comfort violation rate | Envelope held |
|---|---|---|---|---|
| real_raw | 1784 | 100 | 0.1143 | yes |
| real_gated | 1784 | 171 | 0.2478 | yes |
| real_oracle | 1784 | 464 | 0.4238 | yes |

## State distribution by arm

- **real_raw**: {'focus': 0.9590807174888023, 'confusion': 0.01793721973094171, 'frustration': 0.011210762331838564, 'boredom': 0.011771300448430493}
- **real_gated**: {'focus': 0.12556053811659224, 'unknown': 0.8744394618834167}
- **real_oracle**: {'focus': 0.8026905829596461, 'boredom': 0.1776905829596417, 'frustration': 0.00952914798206278, 'confusion': 0.010089686098654708}

## Arms
- **real_raw**: every model prediction applied directly, however unreliable.
- **real_gated**: predictions below the calibrated confidence gate (tau) deferred to 'unknown' instead of applied.
- **real_oracle**: ground-truth labels instead of predictions -- upper bound if affect recognition were perfect.

## Reading these numbers
- The comfort envelope held (zero violations of the hard depth/lateral bounds) in
  every arm, including oracle -- the highest-diversity, most state-change-heavy input
  tested here. This is the first time the controller has been validated against
  variability grounded in real affect-label data rather than a synthetic script.
- Comfort violation rate (soft slew-limit clamps firing) rises with how much the
  state actually changes: raw (11.4%) < gated (24.8%) < oracle (42.4%) -- gating
  trades classification honesty for more physical AR movement (unknown <-> focus
  transitions), a real cost worth stating plainly, not just a free safety win.
- 87.4% deferral at tau=0.8 is itself an honest finding: the real classifier is
  rarely confident enough to justify committing to a specific AR presentation,
  which is a direct, visible consequence of the modest real-data macro-F1 (0.260).
