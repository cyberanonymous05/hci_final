# Affect-Adaptive Interface

Method/system artifact: webcam micro-expression -> affect (MediaPipe + Transformer)
-> heuristic cognitive-state mapper -> adaptive React dashboard. No user study.

## Setup
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    curl -L -o model/face_landmarker.task \
      https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

## Data
Download FER2013 `fer2013.csv` into `data/raw/fer2013/`.
(Aff-Wild2 requires an academic access request; add later.)

## Pipeline
    python scripts/preprocess_fer2013.py
    python -m model.train --task emotion --epochs 20
    python scripts/run_eval.py            # -> results/emotion_eval.json

## Serve + demo
    uvicorn server.app:app --port 8000
    cd web && npm install && npm run dev   # open printed URL

Note: in the FER2013-only configuration the served cognitive state is derived
from the trained emotion head (map_emotion). Once the Aff-Wild2
valence-arousal branch (deferred Task 16) is trained, switch server/infer.py
to map_valence_arousal(va).

## Tests
    python -m pytest
    cd web && npx vitest run
