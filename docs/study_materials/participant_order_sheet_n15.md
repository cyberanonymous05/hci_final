# Participant order sheet — N=15

Condition order is a balanced 3x3 Latin square (each of the 3 orders used 5x).
Passage-to-condition mapping is rotated on a separate cadence (every 3
participants, not every participant) so it is not a fixed function of
condition order — see `docs/user_study_protocol_15min.md` §3.

Passages: `dla` = Growth by Accident, `automata` = Rules Without a Designer,
`percolation` = The Moment Everything Connects
(`web/src/learn/courseContent.ts`; Flesch Reading Ease verified within 0.4 pt
of each other — 48.8 / 49.0 / 49.2).

Replace `{BASE_URL}` with the deployed URL once hosted. Each participant runs
their 3 links **in the listed order** — that order is what controls carryover.

| PID | 1st | 2nd | 3rd |
|---|---|---|---|
| P01 | static / dla | adaptive-2d / automata | yoked / percolation |
| P02 | adaptive-2d / dla | yoked / automata | static / percolation |
| P03 | yoked / dla | static / automata | adaptive-2d / percolation |
| P04 | static / automata | adaptive-2d / percolation | yoked / dla |
| P05 | adaptive-2d / automata | yoked / percolation | static / dla |
| P06 | yoked / automata | static / percolation | adaptive-2d / dla |
| P07 | static / percolation | adaptive-2d / dla | yoked / automata |
| P08 | adaptive-2d / percolation | yoked / dla | static / automata |
| P09 | yoked / percolation | static / dla | adaptive-2d / automata |
| P10 | static / dla | adaptive-2d / automata | yoked / percolation |
| P11 | adaptive-2d / dla | yoked / automata | static / percolation |
| P12 | yoked / dla | static / automata | adaptive-2d / percolation |
| P13 | static / automata | adaptive-2d / percolation | yoked / dla |
| P14 | adaptive-2d / automata | yoked / percolation | static / dla |
| P15 | yoked / automata | static / percolation | adaptive-2d / dla |

URL pattern per cell: `{BASE_URL}/?study=1&condition=<condition>&pid=<PID>&passage=<passage>`

Example, P01's 3 links in order:
1. `{BASE_URL}/?study=1&condition=static&pid=P01&passage=dla`
2. `{BASE_URL}/?study=1&condition=adaptive-2d&pid=P01&passage=automata`
3. `{BASE_URL}/?study=1&condition=yoked&pid=P01&passage=percolation`

## Yoked ordering constraint

A `yoked` link only works once **some** Adaptive session anywhere has
completed and POSTed its trace to the server (`/trace`, FIFO queue, any
device). It is not tied to a specific participant — any completed Adaptive
session unblocks the next queued Yoked request. Practically: get 2-3
participants through their Adaptive slot before anyone's first Yoked slot, or
just accept that a Yoked link may need a short retry if it's early in the
run and the queue is momentarily empty (the page shows "Fetching this
session's adaptation trace…" and a plain-language error if none is queued
yet — refresh once an Adaptive session has finished elsewhere).

## Before sending links out

1. Confirm `{BASE_URL}/health` returns `"deep_arm": true` and all four
   dimensions in `adapting_dimensions`.
2. Run 2-3 pilots yourself first (protocol §9) — check the questionnaire
   takes under ~40s and the passages read as comparable difficulty in
   practice, not just on paper.
3. Each participant needs a working webcam and to grant camera permission —
   `SetupCheck` will not proceed without ~3s of continuous face tracking.
