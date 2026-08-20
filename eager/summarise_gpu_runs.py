"""Collate every GPU run in results/eager/ into one comparison table.

The runs accumulated in two shapes -- single-task files with top-level metrics,
and multi-task files with a `per_dimension` block -- and the whole point of the
overnight sweep is comparing across both. This reads either and prints one table
per dimension, so the deep arm can be read at a glance instead of by opening
eight JSON files.

Sorted by QWK, not accuracy: three of the four dimensions are 79-95%
single-class, so accuracy mostly measures how faithfully a model reproduced the
majority class. Margin over majority is shown alongside for exactly that reason.

    python -m eager.summarise_gpu_runs
    python -m eager.summarise_gpu_runs --dimension Frustration
"""
from __future__ import annotations

import argparse
import glob
import json
import os

DIMENSIONS = ("Engagement", "Boredom", "Confusion", "Frustration")


def _label(path: str, cfg: dict) -> str:
    """Human name for a run, from its config rather than its filename -- the
    filenames were chosen ad hoc across a long night and the config is what
    actually distinguishes the runs."""
    bits = []
    bits.append("facenet" if cfg.get("encoder_arch") == "facenet" else "imagenet")
    bits.append("face-crop" if cfg.get("face_crop") else "whole-frame")
    if cfg.get("multitask"):
        bits.append("multitask")
    n = cfg.get("seeds")
    if n:
        bits.append(f"{n}seed")
    return f"{os.path.basename(path)[:-5]:38s} [{', '.join(bits)}]"


def collect(pattern: str) -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = {d: [] for d in DIMENSIONS}
    for path in sorted(glob.glob(pattern)):
        try:
            d = json.load(open(path))
        except Exception:
            continue
        cfg = d.get("config", {})
        label = _label(path, cfg)

        if "per_dimension" in d:
            for dim, m in d["per_dimension"].items():
                if dim in rows:
                    rows[dim].append({"label": label, **m})
        elif d.get("dimension") in rows:
            rows[d["dimension"]].append({"label": label, **d})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--glob", default="results/eager/*.json")
    ap.add_argument("--dimension", choices=DIMENSIONS)
    args = ap.parse_args()

    rows = collect(args.glob)
    wanted = [args.dimension] if args.dimension else list(DIMENSIONS)

    for dim in wanted:
        rs = [r for r in rows[dim] if r.get("test_qwk_mean") is not None]
        if not rs:
            continue
        rs.sort(key=lambda r: r["test_qwk_mean"], reverse=True)
        maj = rs[0].get("majority_accuracy", 0.0) * 100

        print(f"\n{dim}  (majority baseline {maj:.2f}%)")
        print(f"  {'run':60s} {'QWK':>8s} {'+/-':>6s} {'acc':>8s} {'margin':>8s}")
        print("  " + "-" * 92)
        for r in rs:
            print(f"  {r['label']:60s} "
                  f"{r['test_qwk_mean']:+8.3f} "
                  f"{r.get('test_qwk_std', 0.0):6.3f} "
                  f"{r['test_accuracy_mean'] * 100:7.2f}% "
                  f"{r['test_margin_over_majority'] * 100:+7.2f}")

    if not args.dimension:
        print("\nMean QWK across all four dimensions, per run:")
        by_run: dict[str, list[float]] = {}
        for dim in DIMENSIONS:
            for r in rows[dim]:
                if r.get("test_qwk_mean") is not None:
                    by_run.setdefault(r["label"], []).append(r["test_qwk_mean"])
        # Only runs covering all four are comparable on a mean.
        complete = {k: v for k, v in by_run.items() if len(v) == len(DIMENSIONS)}
        for label, v in sorted(complete.items(), key=lambda kv: -sum(kv[1]) / len(kv[1])):
            print(f"  {label:60s} {sum(v) / len(v):+8.4f}")
        partial = len(by_run) - len(complete)
        if partial:
            print(f"  ({partial} single-dimension run(s) omitted: a mean over a "
                  f"subset is not comparable)")


if __name__ == "__main__":
    main()
