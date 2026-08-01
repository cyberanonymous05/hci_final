# Cross-Modal Affect-Adaptive Interface — Design Spec

**Date:** 2026-07-19
**Type:** Method/system paper (no human study)
**Status:** Approved

## 1. Goal & Paper Framing

A method/system paper on an **affective UI** that morphs in real time from webcam-derived
affect signals. Because no participants are available, the paper makes **no user-benefit
claim**. Claims are limited to:

1. A webcam micro-expression → affect pipeline that works on public datasets.
2. A system artifact (adaptive dashboard + inference server).
3. Quantitative technical evaluation: model metrics, live latency/FPS, and offline
   adaptation-behavior simulation.

Target venues: *Sensors (MDPI)*, *Applied Sciences*, *IEEE Access* tier.

### Contributions
1. Webcam micro-expression → affect pipeline (MediaPipe features + Transformer),
   benchmarked on **FER2013** (basic emotion) and **Aff-Wild2** (valence-arousal).
2. Rule-based affect → cognitive-state mapper (boredom / frustration / focus), stated
   explicitly as a **defined heuristic**, not a learned or validated label.
3. Adaptive UI system: React dashboard morphing layout, color, pacing, and text
   summarization from live model output.
4. Two evaluations: **live demo** (latency/FPS artifact) and **offline simulation**
   (replay dataset sequences through adaptation rules, report adaptation behavior).

### Explicitly out of scope (YAGNI)
- No user study, no per-user calibration.
- **No "zero-shot" marketing claim** — cross-subject splits are reported as evidence, not
  branded as zero-shot.
- No in-browser inference (server-side only).
- **DEAP dropped** — EEG-based, unusable with webcam-only input.

## 2. Architecture

Four isolated components communicating through well-defined interfaces:

- `data/` — dataset loaders, preprocessing (FER2013 images, Aff-Wild2 video frames).
- `model/` — MediaPipe feature extractor + Transformer classifier/regressor, training + eval.
- `server/` — Python inference server (FastAPI + WebSocket), loads trained model.
- `web/` — React dashboard, rule engine, simulation runner.

### Data flow — live inference
webcam → browser → frames over WebSocket → Python (MediaPipe features → Transformer →
affect → cognitive-state rule) → state over WebSocket → React morphs UI.

### Data flow — training
dataset → MediaPipe features → Transformer → checkpoint → server loads at startup.

## 3. Model & Data Pipeline

### Feature extraction (shared)
MediaPipe Face Mesh → 468 landmarks + 52 blendshape coefficients (brow raise, jaw, lip,
eye squint, etc). Blendshapes are the primary micro-expression signal. CPU-capable,
real-time.

### Two training targets (benchmark)
- **FER2013 branch:** 7-class emotion softmax. Input = MediaPipe features per image.
  Risk: FER2013 is 48x48 grayscale; MediaPipe landmarking may fail on low-res faces.
  Fallback: small CNN over raw pixels. Documented honestly.
- **Aff-Wild2 branch:** valence + arousal regression, continuous [-1, 1]. Input = per-frame
  MediaPipe features over a temporal window of N frames.

### Temporal model
- Transformer encoder over a window of N frames of blendshape vectors.
- Aff-Wild2 = video → natural sequences (window = N).
- FER2013 = still images → window = 1 (or MLP head). The asymmetry is documented.

### Cognitive-state mapper (rule layer, not learned)
- From valence-arousal: low arousal → **boredom**; negative valence + high arousal →
  **frustration**; neutral valence + high arousal → **focus**.
- From emotion: angry/disgust/fear → **frustration**; neutral → **focus**; sad + low
  activity → **boredom**.
- Framed in the paper as an explicit **heuristic mapping** — the known weak point, stated
  openly rather than hidden.

### Evaluation metrics
- FER2013: accuracy, per-class F1, confusion matrix vs published baselines.
- Aff-Wild2: CCC (Concordance Correlation Coefficient), RMSE.
- Cross-dataset: agreement analysis of how both map into the shared cognitive-state space.
- Cross-subject splits reported as generalization evidence.

### Reproducibility
Fixed seeds, documented splits (Aff-Wild2 official train/val; FER2013 standard split),
YAML config files.

## 4. Server & Adaptive Web

### Server (`server/`, Python)
- FastAPI + WebSocket endpoint.
- Loads Transformer + MediaPipe once at startup.
- Per frame: decode → MediaPipe features → rolling window buffer (N) → Transformer →
  affect → rule mapper → emit `{state, valence, arousal, confidence, latency_ms}`.
- Health endpoint, model-path config, graceful degrade (no face → emit `unknown`).

### Web (`web/`, React)
**Live demo mode:** webcam capture, downscale frames, stream over WebSocket, drive
adaptation rules. Debug panel: current state, V-A gauge, FPS, latency, blendshape toggle.

**Adaptation rule engine (state → UI):**
- **frustration** → simplify: fewer elements, calm/muted cool colors, slow transitions,
  surface help/summary.
- **boredom** → engage: denser content, brighter accents, faster pacing.
- **focus** → preserve: minimal change, hide distractions, no interruptions.
- Rules are declarative config (JSON), shared with simulation.
- Hysteresis / debounce: minimum dwell time before switching to prevent flicker.

**Simulation mode:** no webcam. Load dataset sequence → replay through same pipeline →
log every adaptation decision. Report: adaptation frequency, state distribution,
transitions/min, dwell times, per-rule fire counts. This is the quantitative UI eval.

**Demo content:** a sample reading/dashboard task page (article + widgets) as the morphing
surface. Screenshot-able for paper figures.

## 5. Testing & Deliverables

### Testing
- `model/`: feature-extraction shape tests, mapper rule tests (V-A → expected state),
  eval-metric function tests, small fixtures.
- `server/`: WebSocket contract test (fake frame → valid state JSON), no-face handling.
- `web/`: rule-engine tests (state → UI config), hysteresis logic, simulation determinism.

### Reproducibility
- Pinned `requirements.txt` / `environment.yml`.
- YAML config: dataset paths, window size N, model dims, seeds.
- README repro steps: download → preprocess → train → eval → serve → demo.
- Checkpoints + eval outputs (tables, confusion matrix, CCC) written to `results/`.
- Scripts (not notebooks) for the pipeline; notebooks optional for figures only.

### Repo layout
```
data/      loaders, preprocessing
model/     features, transformer, train, eval
server/    fastapi, websocket, inference
web/       react app, rules.json, simulation
results/   metrics, figures, checkpoints
docs/      spec, paper notes
```

### Build order
1. `data/` FER2013 loader + preprocessing (unblocked now).
2. `model/` MediaPipe features + Transformer + FER2013 train/eval.
3. Aff-Wild2 branch when access granted (V-A + CCC). Request submitted in parallel.
4. Rule mapper + tests.
5. `server/` FastAPI + WebSocket.
6. `web/` dashboard + rule engine + live demo.
7. Simulation mode + eval.
8. Results, figures, reproducibility pass.

### Known risks
- No cognitive-state ground truth — mapper is heuristic, stated openly.
- MediaPipe on 48x48 FER2013 may fail — CNN fallback.
- Aff-Wild2 access gated (days-weeks) — FER2013 path unblocks all early work.
