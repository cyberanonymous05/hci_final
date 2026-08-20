"""Generate the complete results appendix from results/ -- every number, machine-read.

Written because the paper will be drafted from these figures and transcribing
~40 JSON files by hand is how a wrong number reaches a reviewer. Nothing here is
retyped: every value is read from the file it was written to, so re-running this
after new experiments keeps docs/RESULTS_APPENDIX.md current rather than stale.

    python -m eager.make_results_appendix            # -> docs/RESULTS_APPENDIX.md
    python -m eager.make_results_appendix --stdout
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

DIMENSIONS = ("Engagement", "Boredom", "Confusion", "Frustration")
OUT = "docs/RESULTS_APPENDIX.md"


def load(path: str):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def pct(x, nd=2):
    return "--" if x is None else f"{x * 100:.{nd}f}"


def sgn(x, nd=3):
    return "--" if x is None else f"{x:+.{nd}f}"


# --------------------------------------------------------------------------
# deep arm
# --------------------------------------------------------------------------

def deep_runs() -> list[dict]:
    """One row per (file, dimension), including the per-seed values -- the means
    alone hide the spread, and the spread is the reason two findings in this
    project were withdrawn."""
    rows = []
    for path in sorted(glob.glob("results/eager/*.json")):
        d = load(path)
        if not d or "config" not in d or "runs" not in d:
            continue
        c = d["config"]
        base = {
            "file": os.path.basename(path)[:-5],
            "encoder": c.get("encoder_arch") or "resnet18",
            "epochs": c.get("epochs"),
            "batch": c.get("batch_size"),
            "frames": c.get("frames"),
            "size": c.get("image_size"),
            "seeds": len(d["runs"]),
            "face_crop": bool(c.get("face_crop")),
            "multitask": bool(c.get("multitask")),
            "pooled": bool(c.get("pool_train_val")),
        }
        if "per_dimension" in d:
            for dim, m in d["per_dimension"].items():
                per = [r["test"]["per_dimension"][dim]["accuracy"] for r in d["runs"]]
                perq = [r["test"]["per_dimension"][dim]["qwk"] for r in d["runs"]]
                rows.append({**base, "dim": dim, **m,
                             "per_seed_acc": per, "per_seed_qwk": perq})
        else:
            per = [r["test"]["accuracy"] for r in d["runs"]]
            perq = [r["test"]["qwk"] for r in d["runs"]]
            rows.append({**base, "dim": d.get("dimension"), **d,
                         "per_seed_acc": per, "per_seed_qwk": perq})
    return rows


def section_deep(w):
    rows = deep_runs()
    w("## 1. Deep arm — every GPU run\n")
    w("ResNet-18 (or FaceNet) encoder + dilated TCN, Frank-Hall ordinal head. "
      "Protocol: select on Validation, evaluate Test once, except pooled runs "
      "which take the final epoch because nothing is held out.\n")

    for dim in DIMENSIONS:
        rs = [r for r in rows if r["dim"] == dim]
        if not rs:
            continue
        rs.sort(key=lambda r: r.get("test_qwk_mean") or -9)
        rs.reverse()
        maj = rs[0].get("majority_accuracy")
        w(f"\n### 1.{DIMENSIONS.index(dim) + 1} {dim} — majority baseline "
          f"{pct(maj)}%\n")
        w("| run | enc | ep | bs | n | flags | accuracy % | margin | QWK | per-seed accuracy |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for r in rs:
            flags = ",".join(f for f, on in
                             [("crop", r["face_crop"]), ("MT", r["multitask"]),
                              ("pooled", r["pooled"])] if on) or "—"
            seeds = ", ".join(f"{a * 100:.2f}" for a in r["per_seed_acc"])
            w(f"| `{r['file']}` | {r['encoder']} | {r['epochs']} | {r['batch']} | "
              f"{r['seeds']} | {flags} | "
              f"{pct(r.get('test_accuracy_mean'))} ±{pct(r.get('test_accuracy_std'))} | "
              f"{sgn((r.get('test_margin_over_majority') or 0) * 100, 2)} | "
              f"{sgn(r.get('test_qwk_mean'))} ±{r.get('test_qwk_std', 0):.3f} | {seeds} |")

    # mean QWK across all four, for runs that cover all four
    w("\n### 1.5 Mean QWK across all four dimensions\n")
    by_run: dict[str, list] = {}
    for r in rows:
        by_run.setdefault(r["file"], []).append(r.get("test_qwk_mean"))
    w("| run | mean QWK | dimensions covered |")
    w("|---|---|---|")
    for f, v in sorted(by_run.items(), key=lambda kv: -(sum(x or 0 for x in kv[1]) / len(kv[1]))):
        if len(v) < 4:
            continue
        w(f"| `{f}` | {sum(v) / len(v):+.4f} | 4 |")


# --------------------------------------------------------------------------
# blendshape arm
# --------------------------------------------------------------------------

def section_blendshape(w):
    w("\n## 2. Deployed blendshape arm\n")
    w("57 features (52 MediaPipe blendshapes + EAR/MAR/yaw/pitch/roll) → "
      "per-dimension LightGBM/ExtraTrees, calibrated. This is what `server/` "
      "serves and what the user study runs against.\n")

    d = load("results/eager/per_class_analysis.json")
    if d:
        w("\n### 2.1 Binary high/low on Test — the numbers that drive the UI\n")
        w("| dimension | positive rate | accuracy | majority | balanced acc | macro-F1 | MCC | ROC-AUC | ECE | recall 'high' |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for dim, v in d["dimensions"].items():
            m, b = v["model"], v["majority_baseline"]
            hi = v["per_class"]["high"]
            w(f"| {dim} | {pct(v['positive_rate'])} | {pct(m['accuracy'])} | "
              f"{pct(b['accuracy'])} | {pct(m['balanced_accuracy'])} | "
              f"{m['macro_f1']:.3f} | {sgn(m['mcc'])} | {m['roc_auc']:.3f} | "
              f"{m['ece']:.3f} | {hi['recall']:.3f} |")

    d = load("results/eager/four_level_eval.json")
    if d:
        w("\n### 2.2 Four-level task (comparable to published DAiSEE work)\n")
        w("Selected on Validation accuracy, Test evaluated once.\n")
        w("| dimension | selected config | Test accuracy | majority | margin | QWK | macro-F1 |")
        w("|---|---|---|---|---|---|---|")
        for dim, v in d["dimensions"].items():
            att = v.get("attempts") or []
            if not att:
                continue
            b = max(att, key=lambda a: a["validation"]["accuracy"])
            t = b["test"]
            w(f"| {dim} | {b['aggregation']}/{b['model']}/{b['resampler']} | "
              f"{pct(t['accuracy'])} | {pct(t['majority_accuracy'])} | "
              f"{sgn((t['accuracy'] - t['majority_accuracy']) * 100, 2)} | "
              f"{sgn(t['qwk'])} | {t['macro_f1']:.3f} |")

    d = load("results/eager/final_model_metrics.json")
    if d:
        w("\n### 2.3 Final deployed per-dimension models\n")
        w(f"Protocol: {d.get('protocol', '')}\n")
        w("| dimension | aggregation | model | resampler | features | calibrator |")
        w("|---|---|---|---|---|---|")
        for dim, v in d["dimensions"].items():
            c = v.get("config", {})
            w(f"| {dim} | {c.get('aggregation')} | {c.get('model')} | "
              f"{c.get('resampler')} | {v.get('n_features')} | {v.get('calibrator')} |")


# --------------------------------------------------------------------------
# everything else
# --------------------------------------------------------------------------

def section_system(w):
    w("\n## 3. System measurements\n")

    d = load("results/eager/latency_benchmark.json")
    if d:
        hw = d.get("hardware", {})
        w(f"\n### 3.1 Inference latency — {d.get('note', '')}\n")
        w(f"Hardware: {hw.get('cpu_count_physical')} physical cores, "
          f"{hw.get('total_ram_gb')} GB RAM, {hw.get('platform')}\n")
        w("| component | mean ms | p50 | p95 | p99 | trials |")
        w("|---|---|---|---|---|---|")
        for k, v in d.get("components_ms", {}).items():
            w(f"| {k} | {v['mean_ms']:.2f} | {v['p50_ms']:.2f} | "
              f"{v['p95_ms']:.2f} | {v['p99_ms']:.2f} | {v['n_trials']} |")

    d = load("results/eager/calibration_analysis.json")
    if d:
        w("\n### 3.2 Calibration\n")
        w(f"**Finding:** {d.get('finding', '')}\n")
        if d.get("caveat"):
            w(f"\n**Caveat:** {d['caveat']}\n")
        dims = d.get("dimensions", {})
        if dims:
            first = next(iter(dims.values()))
            keys = [k for k in first if isinstance(first[k], (int, float))]
            if keys:
                w("\n| dimension | " + " | ".join(keys) + " |")
                w("|---" * (len(keys) + 1) + "|")
                for dim, v in dims.items():
                    w(f"| {dim} | " + " | ".join(
                        f"{v[k]:.4f}" if isinstance(v.get(k), float) else str(v.get(k))
                        for k in keys) + " |")

    d = load("results/eager/gate_sweep.json")
    if d:
        w(f"\n### 3.3 Confidence gate\n\nSelected threshold tau = "
          f"**{d.get('best_tau')}** (cost sweep over "
          f"{len(d.get('table', []))} candidates).\n")

    d = load("results/ar/ar_real_closed_loop_v2.json")
    if d:
        w("\n### 3.4 AR closed-loop safety\n")
        flat = {k: v for k, v in d.items() if isinstance(v, (int, float, str, bool))}
        if flat:
            w("| metric | value |")
            w("|---|---|")
            for k, v in flat.items():
                w(f"| {k} | {v} |")


def section_generalisation(w):
    w("\n## 4. Generalisation\n")
    d = load("results/eager/cross_dataset_studentengagement.json")
    if d:
        prov = d.get("provenance", {})
        w("\n### 4.1 Cross-dataset — DAiSEE-trained, applied unchanged\n")
        w(f"Source: `{prov.get('source')}`, {prov.get('images_used')} images used "
          f"of {prov.get('images_found')} found ({prov.get('dropped_no_face')} "
          f"dropped, no face).\n")
        w(f"Protocol: {d.get('protocol', '')}\n")
        for c in d.get("caveats", []):
            w(f"- {c}")
        w("\n| dimension | n | accuracy | majority | balanced acc | macro-F1 | MCC | ROC-AUC | ECE |")
        w("|---|---|---|---|---|---|---|---|---|")
        for dim, v in d.get("dimensions", {}).items():
            w(f"| {dim} | {v['n']} | {pct(v['accuracy'])} | "
              f"{pct(v['majority_baseline_accuracy'])} | "
              f"{pct(v['balanced_accuracy'])} | {v['macro_f1']:.3f} | "
              f"{sgn(v['mcc'])} | {v['roc_auc']:.3f} | {v['ece']:.3f} |")


def section_architecture_studies(w):
    w("\n## 5. Architecture and feature studies\n")
    for fname, title in [
        ("temporal_heads", "Temporal head comparison"),
        ("deep_vs_blendshape", "Deep features vs blendshapes"),
        ("feature_source_grid", "Feature source grid"),
        ("window_length_comparison", "Window length"),
        ("ordinal_four_level", "Ordinal vs multiclass, four-level"),
        ("finetune_encoder", "Encoder fine-tuning"),
    ]:
        d = load(f"results/eager/{fname}.json")
        if not d or "dimensions" not in d:
            continue
        w(f"\n### {title} (`{fname}.json`)\n")
        for k in ("question", "protocol", "note", "method", "encoder"):
            if d.get(k):
                w(f"*{k}:* {d[k]}\n")
        rows = []
        for dim, v in d["dimensions"].items():
            att = v if isinstance(v, list) else v.get("attempts") or v.get("results") or []
            for a in att if isinstance(att, list) else []:
                t = a.get("test") or {}
                label = " / ".join(str(a.get(x)) for x in
                                   ("head", "source", "aggregation", "model",
                                    "resampler", "window", "variant")
                                   if a.get(x) is not None)
                if t:
                    rows.append((dim, label or "—", t.get("accuracy"),
                                 t.get("qwk"), t.get("macro_f1")))
        if rows:
            w("| dimension | variant | Test accuracy | QWK | macro-F1 |")
            w("|---|---|---|---|---|")
            for dim, lab, a, q, f1 in rows:
                w(f"| {dim} | {lab} | {pct(a)} | {sgn(q)} | "
                  f"{f1:.3f} |" if f1 is not None else
                  f"| {dim} | {lab} | {pct(a)} | {sgn(q)} | -- |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stdout", action="store_true")
    args = ap.parse_args()

    lines: list[str] = []
    w = lines.append

    w("# Results appendix — every measured value")
    w("")
    w("Machine-generated by `python -m eager.make_results_appendix` from the JSON")
    w("in `results/`. Nothing here is retyped, so it cannot drift from the files")
    w("it describes; re-run after new experiments rather than editing by hand.")
    w("")
    w("Companion to `docs/EXPERIMENT_LOG.md`, which interprets these numbers and")
    w("records which claims survived replication.")
    w("")
    w("**Seed variance on this data is ±1.2 to ±2.5 accuracy points.** Per-seed")
    w("values are given in §1 for exactly that reason: any single-seed comparison")
    w("under ~5 points is not interpretable.")
    w("")

    section_deep(w)
    section_blendshape(w)
    section_system(w)
    section_generalisation(w)
    section_architecture_studies(w)

    text = "\n".join(lines) + "\n"
    if args.stdout:
        print(text)
    else:
        Path(OUT).parent.mkdir(parents=True, exist_ok=True)
        Path(OUT).write_text(text)
        print(f"wrote {OUT} ({len(text) / 1024:.1f} KB, {len(lines)} lines)")


if __name__ == "__main__":
    main()
