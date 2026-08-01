"""Inference latency and computational efficiency benchmark for the live system
(server/multitask_infer.py), broken down per component. Run on this machine's CPU
(no GPU used in the live inference path -- LightGBM + SHAP TreeExplainer are
CPU-only); report hardware alongside the numbers, as any latency claim must.
"""
import json
import pickle
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

from eager.daisee_ingest import _index_videos
from model.landmark_features import extract_face_features
from server.multitask_infer import MultiTaskInferencer, FEATURE_NAMES

N_TRIALS = 200


def time_it(fn, n=N_TRIALS):
    # warm-up (JIT/cache effects, especially first-call model loading overhead)
    for _ in range(5):
        fn()
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    times = np.array(times)
    return {
        "mean_ms": float(times.mean()), "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)), "p99_ms": float(np.percentile(times, 99)),
        "n_trials": n,
    }


def main():
    videos = _index_videos(Path("data/raw/daisee/DataSet/Train"))
    vpath = next(iter(videos.values()))
    cap = cv2.VideoCapture(str(vpath))
    ok, frame = cap.read()
    cap.release()
    assert ok

    print("=== component: MediaPipe feature extraction (blendshapes+landmarks+EAR/MAR/pose) ===")
    extraction_timing = time_it(lambda: extract_face_features(frame))
    print(extraction_timing)

    inferencer = MultiTaskInferencer(gate_tau=0.6)
    window = np.tile(
        np.concatenate([
            extract_face_features(frame)["blendshapes"],
            np.array([extract_face_features(frame)[k] for k in ["ear", "mar", "yaw", "pitch", "roll"]], dtype=np.float32),
        ]),
        (16, 1),
    ).astype(np.float32)

    print("\n=== component: single-dimension LightGBM predict_proba ===")
    x = window.mean(axis=0, keepdims=True)
    model = inferencer.models["Confusion"]
    lgbm_timing = time_it(lambda: model.predict_proba(x))
    print(lgbm_timing)

    print("\n=== component: single-dimension SHAP explanation ===")
    shap_timing = time_it(lambda: inferencer._explain("Confusion", x))
    print(shap_timing)

    print("\n=== end-to-end: full infer() call (4 dimensions + explanation) ===")
    e2e_timing = time_it(lambda: inferencer.infer(window))
    print(e2e_timing)

    print("\n=== model sizes (on disk) ===")
    model_sizes = {}
    for dim in ["engagement", "boredom", "confusion", "frustration"]:
        p = Path(f"results/eager/per_dimension_models/{dim}.pkl")
        model_sizes[dim] = p.stat().st_size
        print(f"  {dim}.pkl: {p.stat().st_size / 1024:.1f} KB")
    mt_path = Path("results/eager/multitask_ordinal_model.pt")
    if mt_path.exists():
        model_sizes["multitask_ordinal_pt"] = mt_path.stat().st_size
        print(f"  multitask_ordinal_model.pt: {mt_path.stat().st_size / 1024:.1f} KB")

    import torch
    from eager.multitask_ordinal import SharedMultiTaskOrdinal
    mt_model = SharedMultiTaskOrdinal()
    n_params = sum(p.numel() for p in mt_model.parameters())
    print(f"  multitask ordinal model parameter count: {n_params}")

    hardware = {
        "platform": platform.platform(), "processor": platform.processor(),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "total_ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "python_version": platform.python_version(),
    }
    print("\n=== hardware ===")
    print(json.dumps(hardware, indent=2))

    out = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": hardware,
        "note": "CPU-only inference path (LightGBM + SHAP TreeExplainer); no GPU used live.",
        "components_ms": {
            "mediapipe_feature_extraction": extraction_timing,
            "single_dim_lgbm_predict": lgbm_timing,
            "single_dim_shap_explain": shap_timing,
            "end_to_end_infer_4dim_plus_explanation": e2e_timing,
        },
        "model_sizes_bytes": model_sizes,
        "multitask_ordinal_param_count": n_params,
    }
    with open("results/eager/latency_benchmark.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nwrote results/eager/latency_benchmark.json")


if __name__ == "__main__":
    main()
