"""Generate the manuscript's figures from the result JSONs.

Every figure is derived from a committed results file, so re-running this after
re-running the experiments keeps the paper and the numbers in sync. Output goes
to docs/manuscript/figures/ as PDF (vector, which is what the venue wants).

    python make_paper_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("docs/manuscript/figures")
DIMENSIONS = ["Engagement", "Boredom", "Confusion", "Frustration"]

# Colour-blind-safe; grey is deliberately the "no skill" reference.
C_OLD, C_NEW, C_BASE = "#7f7f7f", "#1f77b4", "#d62728"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "figure.dpi": 150, "savefig.bbox": "tight", "axes.spines.top": False,
    "axes.spines.right": False,
})


def load():
    old = json.load(open("results/eager/per_class_analysis.json"))["dimensions"]
    new = json.load(open("results/eager/final_model_metrics.json"))["dimensions"]
    return old, new


def fig_discrimination(old, new):
    """ROC-AUC and MCC against the no-skill line -- the headline honest result."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    x = np.arange(len(DIMENSIONS))
    w = 0.36

    auc_o = [old[d]["model"]["roc_auc"] for d in DIMENSIONS]
    auc_n = [new[d]["test"]["roc_auc"] for d in DIMENSIONS]
    axes[0].bar(x - w/2, auc_o, w, label="baseline", color=C_OLD)
    axes[0].bar(x + w/2, auc_n, w, label="selected", color=C_NEW)
    axes[0].axhline(0.5, color=C_BASE, ls="--", lw=1.2, label="chance (0.5)")
    axes[0].set_ylim(0.40, 0.85)
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_title("(a) Discrimination")

    mcc_o = [old[d]["model"]["mcc"] for d in DIMENSIONS]
    mcc_n = [new[d]["test"]["mcc"] for d in DIMENSIONS]
    axes[1].bar(x - w/2, mcc_o, w, label="baseline", color=C_OLD)
    axes[1].bar(x + w/2, mcc_n, w, label="selected", color=C_NEW)
    axes[1].axhline(0.0, color=C_BASE, ls="--", lw=1.2, label="chance (0.0)")
    axes[1].set_ylabel("Matthews correlation")
    axes[1].set_title("(b) Chance-corrected agreement")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([d[:4] for d in DIMENSIONS])
        ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "discrimination.pdf")
    plt.close(fig)


def fig_accuracy_trap(old, new):
    """Accuracy against the majority-class baseline it fails to beat."""
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    x = np.arange(len(DIMENSIONS))
    w = 0.26

    maj = [old[d]["majority_baseline"]["accuracy"] for d in DIMENSIONS]
    acc_o = [old[d]["model"]["accuracy"] for d in DIMENSIONS]
    acc_n = [new[d]["test"]["accuracy"] for d in DIMENSIONS]

    ax.bar(x - w, maj, w, label="majority-class baseline", color=C_BASE, alpha=0.85)
    ax.bar(x, acc_o, w, label="baseline model", color=C_OLD)
    ax.bar(x + w, acc_n, w, label="selected model", color=C_NEW)

    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels([d[:4] for d in DIMENSIONS])
    ax.set_title("Accuracy is not informative here")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "accuracy_trap.pdf")
    plt.close(fig)


def fig_minority_recall(old, new):
    """How many of the rare 'high' clips each model actually finds."""
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    x = np.arange(len(DIMENSIONS))
    w = 0.36

    r_o = [old[d]["per_class"]["high"]["recall"] for d in DIMENSIONS]
    r_n = [new[d]["test"]["per_class"]["high"]["recall"] for d in DIMENSIONS]
    sup = [new[d]["test"]["per_class"]["high"]["support"] for d in DIMENSIONS]

    ax.bar(x - w/2, r_o, w, label="baseline", color=C_OLD)
    ax.bar(x + w/2, r_n, w, label="selected", color=C_NEW)
    for i, (a, b, s) in enumerate(zip(r_o, r_n, sup)):
        ax.text(i, max(a, b) + 0.03, f"n={s}", ha="center", fontsize=7, color="#555")

    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Recall on the 'high' class")
    ax.set_xticks(x)
    ax.set_xticklabels([d[:4] for d in DIMENSIONS])
    ax.set_title("Minority-class detection")
    ax.legend(frameon=False, loc="upper center")
    fig.tight_layout()
    fig.savefig(OUT / "minority_recall.pdf")
    plt.close(fig)


def fig_calibration(old, new):
    """ECE before and after the calibration-objective fix."""
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    x = np.arange(len(DIMENSIONS))
    w = 0.36

    e_o = [old[d]["model"]["ece"] for d in DIMENSIONS]
    e_n = [new[d]["test"]["ece"] for d in DIMENSIONS]
    ax.bar(x - w/2, e_o, w, label="NLL-fitted temperature", color=C_OLD)
    ax.bar(x + w/2, e_n, w, label="ECE-fitted calibrator", color=C_NEW)

    ax.set_ylabel("Expected calibration error")
    ax.set_xticks(x)
    ax.set_xticklabels([d[:4] for d in DIMENSIONS])
    ax.set_title("Calibration error, lower is better")
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT / "calibration.pdf")
    plt.close(fig)


def fig_latency():
    """Per-component inference latency against the real-time budget."""
    lat = json.load(open("results/eager/latency_benchmark.json"))

    comps_ms = lat["components_ms"]

    def find(*keys):
        for k, v in comps_ms.items():
            if any(s in k.lower() for s in keys):
                return v
        return None

    comps = [("MediaPipe\nextraction", find("mediapipe")),
             ("LightGBM\ninference", find("lgbm")),
             ("SHAP\nexplanation", find("shap"))]
    comps = [(n, d) for n, d in comps if d]
    if not comps:
        return

    def get(d, stat):
        return d[f"{stat}_ms"]

    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    x = np.arange(len(comps))
    means = [get(d, "mean") for _, d in comps]
    p95 = [get(d, "p95") for _, d in comps]

    ax.bar(x - 0.2, means, 0.4, label="mean", color=C_NEW)
    ax.bar(x + 0.2, p95, 0.4, label="p95", color=C_OLD)
    ax.axhline(33.3, color=C_BASE, ls="--", lw=1.2, label="30 fps budget (33.3 ms)")
    ax.set_ylabel("Latency (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels([n for n, _ in comps])
    ax.set_title("Per-frame inference cost")
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT / "latency.pdf")
    plt.close(fig)


def fig_cross_dataset():
    """Transfer to an independent dataset, against chance."""
    path = Path("results/eager/cross_dataset_studentengagement.json")
    if not path.exists():
        return
    cd = json.load(open(path))["dimensions"]
    dims = [d for d, r in cd.items() if "skipped" not in r]
    if not dims:
        return

    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    x = np.arange(len(dims))
    daisee = json.load(open("results/eager/final_model_metrics.json"))["dimensions"]

    ax.bar(x - 0.2, [daisee[d]["test"]["roc_auc"] for d in dims], 0.4,
           label="DAiSEE test", color=C_NEW)
    ax.bar(x + 0.2, [cd[d]["roc_auc"] for d in dims], 0.4,
           label="independent dataset", color=C_OLD)
    ax.axhline(0.5, color=C_BASE, ls="--", lw=1.2, label="chance")

    ax.set_ylim(0.35, 0.85)
    ax.set_ylabel("ROC-AUC")
    ax.set_xticks(x)
    ax.set_xticklabels([d[:4] for d in dims])
    ax.set_title("Cross-dataset transfer")
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT / "cross_dataset.pdf")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    old, new = load()
    fig_discrimination(old, new)
    fig_accuracy_trap(old, new)
    fig_minority_recall(old, new)
    fig_calibration(old, new)
    fig_latency()
    fig_cross_dataset()
    made = sorted(p.name for p in OUT.glob("*.pdf"))
    print(f"wrote {len(made)} figures to {OUT}/")
    for m in made:
        print("  ", m)


if __name__ == "__main__":
    main()
