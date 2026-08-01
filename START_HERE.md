# HCI Final Package — Index

This is the complete, self-contained deliverable for the affect-adaptive HCI
framework project. Start here.

## What you need right now

| I want to... | Go to |
|---|---|
| **Read the paper** | `docs/manuscript/manuscript.pdf` (compiled) / `manuscript.tex` (source) |
| **Present to my mentor** | `docs/presentation/mentor_presentation_script.html` — open in a browser |
| **See the full research writeup with charts** | `docs/research_report.html` — open in a browser |
| **Run the human-subject study** | `docs/user_study_protocol.md` for the design; `docs/study_materials/` for the consent form + questionnaires (`printable_study_packet.html` is the print-ready version) |
| **Get the project running on my machine** | `SETUP_ON_YOUR_MACHINE.md` |
| **See the raw numeric results** | `results/eager/*.json`, `results/staged_validation/*.json`, `results/ar/*.json` |
| **See the original design/planning docs from earlier in the project** | `docs/superpowers/` |

## What's NOT in this package (and why)

The raw DAiSEE video dataset (15GB) and large cached feature arrays (~750MB)
were excluded to keep this package small (~11MB vs. the original ~16GB). They
are **not needed** to run the live system, present the work, or run the human
study — only to retrain the models from scratch. `SETUP_ON_YOUR_MACHINE.md`
§5 explains how to get them back if you ever need to.

## Before you use the manuscript for real submission

One citation in `manuscript.tex` is marked `\todocite{...}` in red — it covers
the DAiSEE literature benchmark range (59–78% accuracy) cited in the Related
Work section, which was assembled from a web search summary rather than
verified against each primary source individually. Confirm the exact
authors/year/venue before submitting. Also fill in the `[Author names]` /
`[Affiliations]` / `[Contact email]` placeholders on the title page.

## Quick status summary

- Classifier work: done, honestly evaluated, literature-comparable (macro-F1
  0.48–0.61 per dimension).
- System: built and tested (127+ automated tests passing across Python and
  TypeScript).
- Human-subject study: **not run** — protocol, consent form, and
  questionnaires are ready; you need participants + ethics sign-off to
  execute it.
