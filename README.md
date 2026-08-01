# Explainable Affect-Adaptive Interface

Real-time system that estimates four cognitive-state dimensions (Engagement,
Boredom, Confusion, Frustration) from webcam video and adapts an interface in
response, with a SHAP-based explanation attached to every adaptation.

Pipeline: MediaPipe Face Landmarker (52 blendshapes + EAR/MAR/head-pose) ->
four independently calibrated LightGBM classifiers -> deterministic rule-based
decision engine (confidence gate + hysteresis) -> four orthogonal interface axes
and an AR presentation layer with a hard comfort envelope.

**No human-subject study.** This is a technical framework and system artifact.
No claim is made that the adaptive interface improves task performance, reduces
workload, or is preferred by users; `docs/user_study_protocol.md` specifies the
evaluation that would be required to make such a claim.

## Setup

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    curl -L -o model/face_landmarker.task \
      https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

**macOS + LightGBM.** The lightgbm PyPI wheel bundles its own libomp, as does
torch; whichever registers second becomes unusable and the process segfaults
(unpickling a Booster one way, `torch.nn.functional.layer_norm` the other).
Install lightgbm from conda-forge so it links the environment's shared libomp:

    conda install -c conda-forge lightgbm=4.6.0

`conftest.py` additionally imports lightgbm before pytest collects anything, so
import order within the suite cannot reintroduce the clash.

## Data

DAiSEE (Gupta et al., 2016), ~9,000 webcam clips with four non-exclusive ordinal
affect labels. Available from the [official request
form](https://people.iith.ac.in/vineethnb/resources/daisee/index.html) or, without
the wait, a public mirror:

    kaggle datasets download olgaparfenova/daisee -p /tmp/daisee --unzip
    mkdir -p data/raw/daisee
    ln -s /tmp/daisee/DAiSEE/DataSet data/raw/daisee/DataSet
    cp /tmp/daisee/DAiSEE/Labels/*.csv data/raw/daisee/Labels/

Expected layout:

    data/raw/daisee/
      Labels/{Train,Validation,Test}Labels.csv
      DataSet/{Train,Validation,Test}/<subject>/<clip>/<clip>.avi

Verify before extracting -- all three splits should match 100%:

    python -c "
    from pathlib import Path; import pandas as pd
    from eager.daisee_ingest import _index_videos
    for s in ['Train','Validation','Test']:
        idx=_index_videos(Path('data/raw/daisee/DataSet')/s)
        df=pd.read_csv(f'data/raw/daisee/Labels/{s}Labels.csv'); df.columns=[c.strip() for c in df.columns]
        m=sum(1 for c in df.ClipID if Path(str(c)).stem in idx)
        print(f'{s}: {m}/{len(df)}')"

Clips ship in two container formats (8,232 `.avi` + 836 `.mp4` = 9,068). A check
that counts only `.avi` will wrongly report ~9% missing.

`data/raw/` is gitignored: DAiSEE's terms forbid redistribution.

## Reproducing the results

Feature extraction first -- ~30-45 min over 8,571 clips, cached thereafter:

    python -m eager.run_extended_ingest      # -> results/eager/real_face_cache_extended.npz

Then, by paper section:

| Output | Command |
|---|---|
| Per-dimension models + calibration | `python -m eager.train_per_dimension_models` |
| Per-dimension protocol comparison | `python -m eager.per_dimension_eval` |
| Per-class metrics vs trivial baselines | `python -m eager.per_class_analysis` |
| Calibration / ECE diagnosis | `python -m eager.calibration_analysis` |
| Improvement grid (aggregation x model x resampling) | `python -m eager.improve_weak_dimensions` |
| Final per-dimension models | `python -m eager.train_final_models` |
| Four-level eval (comparable to published work) | `python -m eager.four_level_eval` |
| Cross-dataset (open dataset) | `python -m eager.run_cross_dataset_se --root <dir>` |
| Paper figures | `python make_paper_figures.py` |
| Ablation study | `python -m eager.ablation_study` |
| Multi-task ordinal comparison | `python -m eager.multitask_ordinal` |
| Latency benchmark | `python -m eager.benchmark_latency` |
| AR closed-loop safety validation | `python -m ar.run_real_closed_loop_v2` |
| Cross-dataset validation (needs EngageNet) | `python -m eager.run_cross_dataset --help` |

Results land in `results/eager/` and `results/ar/` as JSON.

### Reading the numbers

Three of the four dimensions are 79-95% single-class, so accuracy is close to
uninformative -- a classifier that ignores its input entirely scores 79-96%.
`eager/per_class_analysis.py` therefore reports every dimension against a
majority-class baseline alongside ROC-AUC and MCC, which are the threshold-free
and chance-corrected checks. Read those, not accuracy.

Headline results on DAiSEE Test, after per-dimension selection on Validation:

| Dimension | ROC-AUC | MCC | 'high' recall |
|---|---|---|---|
| Engagement | 0.783 | 0.218 | 0.910 |
| Boredom | 0.636 | 0.177 | 0.464 |
| Frustration | 0.611 | 0.028 | 0.050 |
| Confusion | 0.489 | 0.010 | 0.108 |

Confusion is at chance and stayed there across all 48 configurations tried, as
well as under CORAL, BiLSTM, Transformer and raw-landmark variants.

On the four-level task published benchmarks use, Engagement reaches 51.7%
against a 49.4% majority rate -- roughly twelve points below the published state
of the art (66.6%). The gap is the input representation: 57 hand-designed
blendshape features, chosen for 10.4 ms CPU extraction and per-feature
nameability, against deep encoders over raw frames. See
`eager/four_level_eval.py`.

## Serve + demo

    uvicorn server.multitask_app:app --port 8000
    cd web && npm install && npm run dev

`server/app.py` is the earlier FER2013-emotion-head deployment, retained for
reference; the study conditions and the paper both use `multitask_app`.

## Tests

    python -m pytest          # 166 passed
    cd web && npx vitest run  # 60 passed

(One test needs the raw DAiSEE videos and skips automatically when absent.)

## Layout

    eager/     DAiSEE ingestion, training, evaluation, analysis
    model/     MediaPipe feature extraction, transformer, config
    server/    FastAPI + WebSocket inference services
    ar/        AR rule table, comfort envelope, closed-loop simulation
    web/       React 19 + TypeScript study interface
    tests/     Python test suite
    docs/      manuscript, research report, study protocol
