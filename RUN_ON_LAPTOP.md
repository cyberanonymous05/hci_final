# Running the study on your laptop

Everything needed to run human evaluation is in this folder. The DAiSEE dataset
is **not** here and is **not needed** — it is only for retraining. The trained
models that the live system actually uses are included.

---

## 1. Install (once, ~10 minutes)

**Python 3.11+ and Node 18+ required.**

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd web && npm install && cd ..
```

On macOS, install lightgbm from conda-forge instead of the pip wheel — the pip
build bundles its own libomp and segfaults alongside torch:

```bash
conda install -c conda-forge lightgbm=4.6.0
```

## 2. Start it (two terminals)

```bash
# terminal 1
uvicorn server.multitask_app:app --port 8000

# terminal 2
cd web && npm run dev
```

## 3. Confirm all four dimensions can adapt — do this before every session

```bash
curl -s localhost:8000/health
```

You need **`"deep_arm": true`** and all four dimensions in
`adapting_dimensions`.

If `deep_arm` is false, Confusion and Frustration cannot drive the interface:
the blendshape models put them at chance (ROC-AUC 0.510 and 0.528), and the deep
model is the only reason they work. Check that
`results/eager/gpu_checkpoints/deployed_multitask.pt` (48 MB) exists and that
`torch` installed. **A session run without the deep arm is a different
experiment and must not be pooled with the others** — it is recorded in each
export as `serverHealthAtStart` so you can tell them apart afterwards.

The deep arm runs fine on a laptop CPU (285 ms per 3.2-second window). A GPU
makes it 10.6 ms but is not required.

---

## 4. Running one participant (15 minutes)

Three conditions, Latin-square counterbalanced. **Run an `adaptive-2d` session on
this laptop before the first `yoked` one** — the Yoked condition replays a real
previous participant's trace and refuses to run without one, because a synthetic
trace is not a control. Use the same browser profile throughout (the trace is
kept in localStorage).

| Order | URL |
|---|---|
| A | `http://localhost:5173/?study=1&pid=P01&condition=static` |
| B | `http://localhost:5173/?study=1&pid=P01&condition=adaptive-2d` |
| C | `http://localhost:5173/?study=1&pid=P01&condition=yoked` |

Each opens the **setup check** first: it needs 3 seconds of continuous face
tracking and shows the live per-dimension readings. If tracking will not
stabilise, screen the participant out — an untracked participant produces a
session where the interface never adapts, which in the data is indistinguishable
from adaptation not helping.

After each condition the app offers a **Download results** button. Save it as
`P01_static.json` etc. Then give the participant the paper micro-questionnaire
(`docs/study_materials/`).

Counterbalance the condition order across participants; do not run everyone A-B-C.

---

## 5. What to read before collecting data

- **`docs/user_study_protocol_15min.md`** — the protocol to run. Read §2 first:
  which estimator serves which dimension decides what the study can claim.
- `docs/study_materials/` — consent form and questionnaires. Fill in the
  bracketed researcher/institution fields.

**Ethics approval is required before any session and is the critical path**
(typically 2–6 weeks). Neither document is ethics clearance.

Target **N = 30 usable**; recruit ~36, since 15–20% typically fail the
face-tracking screen.

---

## 6. Also in this folder

| | |
|---|---|
| `docs/EXPERIMENT_LOG.md` | Every experiment, what it measured, which claims survived replication |
| `docs/RESULTS_APPENDIX.md` | Every measured number, machine-generated, with per-seed values |
| `docs/manuscript/` | The paper draft |
| `?learn=1` | The adaptive course — the thing to demo to people |
| `?showcase=1` | Presentation dashboard, built for a projector |

Run the tests any time to confirm nothing is broken:

```bash
python -m pytest          # 201 passed, 2 skipped (the 2 need the dataset)
cd web && npx vitest run  # 107 passed
```

---

## 7. If something is wrong

| Symptom | Cause |
|---|---|
| `deep_arm: false` | Missing checkpoint or torch — see §3. Confusion/Frustration will not adapt |
| Setup check stuck on "waiting for permission" | Browser blocked the camera; grant it and reload |
| "Model server: unreachable" | Terminal 1 is not running |
| Yoked refuses to start | No trace yet — run an `adaptive-2d` session first, same browser profile |
| Interface never changes | Check the setup check shows readings, and that `gate` is `apply` rather than `defer` |
