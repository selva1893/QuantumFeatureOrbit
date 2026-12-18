#!/usr/bin/env python3
"""
Redraw Figures 2-6 of the paper from the CSV/JSON outputs of qfo_experiments.py.

Usage:
    python make_paper_figures.py                 # reads ./results, writes ./paper_figures
    python make_paper_figures.py --results results --out paper_figures
"""
import argparse, json, os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORDER = ["Logistic Regression", "SVM (RBF)", "Random Forest", "XGBoost", "Classical MLP",
         "Standard Quantum-Kernel SVM", "Fixed Multi-stage Quantum Kernel", "Trainable Quantum Kernel", "QFO (proposed)"]
SHORT = {"Logistic Regression": "Logistic regression", "SVM (RBF)": "SVM (RBF)", "Random Forest": "Random forest",
         "XGBoost": "XGBoost", "Classical MLP": "MLP", "Standard Quantum-Kernel SVM": "Standard quantum kernel",
         "Fixed Multi-stage Quantum Kernel": "Fixed multi-stage kernel", "Trainable Quantum Kernel": "Trainable quantum kernel",
         "QFO (proposed)": "QFO (proposed)"}
CL, FOC = "#4C72B0", "#C44E52"          # classical blue, QFO red
QC = "#8C8C8C"                          # quantum baselines grey

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})


def colour(m):
    return FOC if m == "QFO (proposed)" else (CL if ORDER.index(m) < 5 else QC)


def letter(ax, s, dx=-0.18):
    ax.text(dx, 1.02, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


def dotplot(ax, groups, values, colours, rng):
    """Individual runs as jittered points, five-run mean as a vertical tick."""
    n = len(groups)
    for i, (v, c) in enumerate(zip(values, colours)):
        y = n - 1 - i
        ax.scatter(v, y + rng.uniform(-0.12, 0.12, len(v)), s=10, color=c, alpha=0.6, lw=0, zorder=2)
        ax.plot([np.mean(v)] * 2, [y - 0.3, y + 0.3], color=c, lw=2, zorder=3)
    ax.set_yticks(range(n)); ax.set_yticklabels(groups[::-1])
    ax.set_ylim(-0.6, n - 0.4); ax.grid(axis="y", color="#E5E5E5", lw=0.5, zorder=0)


def main():
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    ap.add_argument("--results", default=str(here / "results"))
    ap.add_argument("--out", default=str(here / "paper_figures"))
    a = ap.parse_args()
    res, out = Path(a.results), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rd = lambda ds, f: pd.read_csv(res / ds / f)
    rng = np.random.default_rng(0)

    # Figure 2: comparison of all models
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 3.0), gridspec_kw=dict(wspace=0.22), sharey=True)
    for ax, ds, ttl in zip(axs, ["magic", "banknote"], ["MAGIC: XGBoost highest, QFO 86.3%", "Banknote: ceiling at 100%"]):
        per = rd(ds, "per_run_metrics.csv")
        dotplot(ax, [SHORT[m] for m in ORDER], [per[per.model == m].accuracy.values for m in ORDER], [colour(m) for m in ORDER], rng)
        ax.set_title(ttl); ax.set_xlabel("Test accuracy (%)")
    axs[0].set_xlim(77, 90); axs[1].set_xlim(96.8, 100.5); axs[1].set_xticks([97, 98, 99, 100])
    letter(axs[0], "a"); letter(axs[1], "b", dx=-0.12)
    fig.savefig(out / "figure2_comparison.png"); plt.close(fig)

    # Figure 3: QFO confusion matrices on MAGIC
    cm = rd("magic", "table_confusion_qfo.csv")
    fig, axs = plt.subplots(1, len(cm), figsize=(6.3, 1.65), gridspec_kw=dict(wspace=0.12))
    for ax, (_, r) in zip(np.atleast_1d(axs), cm.iterrows()):
        M = np.array([[r.TN, r.FP], [r.FN, r.TP]])
        ax.imshow(M, cmap="Blues", vmin=0, vmax=2000)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=7, color="white" if M[i, j] > 1000 else "black")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_yticklabels(["0", "1"] if ax is axs[0] else [])
        ax.set_title(f"Run {int(r.run)}", loc="center"); ax.set_xlabel("Predicted")
        for s in ax.spines.values(): s.set_visible(False)
        ax.tick_params(length=0)
    axs[0].set_ylabel("True")
    fig.savefig(out / "figure3_confusion_magic.png"); plt.close(fig)

    # Figure 4: ablation on MAGIC
    abl = rd("magic", "ablation_per_run.csv"); cfgs = list(dict.fromkeys(abl.config))
    lab = {"A1": "A1 Encoding only", "A2": "A2 Stages, uniform weights", "A3": "A3 Stages, trained weights only",
           "A4": "A4 No entanglement", "A5": "A5 Orbit depth T = 2", "A6": "A6 Complete QFO"}
    keys = [c.split(":")[0] for c in cfgs]
    cols = [FOC if k == "A6" else ("#DD8452" if k == "A4" else "#6B6B6B") for k in keys]
    fig, ax = plt.subplots(figsize=(5.2, 2.5))
    dotplot(ax, [lab[k] for k in keys], [abl[abl.config == c].accuracy.values for c in cfgs], cols, rng)
    ax.set_xlabel("Test accuracy (%)"); ax.set_xlim(79, 87.5)
    ax.set_title("MAGIC: removing entanglement costs 6 points")
    fig.savefig(out / "figure4_ablation_magic.png"); plt.close(fig)

    # Figure 5: learned aggregation weights
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    for j, (ds, c, nm) in enumerate((("magic", FOC, "MAGIC"), ("banknote", "#6B6B6B", "Banknote"))):
        hist = json.loads((res / ds / "qfo_training_history.json").read_text())
        W = np.array([v["weights"] for v in hist.values()])
        xx = np.arange(W.shape[1]) + (j - 0.5) * 0.36
        ax.bar(xx, W.mean(0), width=0.34, color=c, label=nm, hatch=None if j == 0 else "///",
               edgecolor="white" if j == 0 else "black", lw=0.4)
        for row in W: ax.scatter(xx, row, s=5, color="black", zorder=3, lw=0)
    ax.set_xticks(range(W.shape[1])); ax.set_xlabel("Orbit stage t"); ax.set_ylabel("Learned weight $w_t$")
    ax.set_ylim(0, 1.08); ax.legend(loc="upper left"); ax.set_title("Training collapses onto the last stage")
    fig.savefig(out / "figure5_weights.png"); plt.close(fig)

    # Figure 6: robustness to Gaussian noise
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.5), gridspec_kw=dict(wspace=0.3))
    for ax, ds, ttl in zip(axs, ["magic", "banknote"], ["MAGIC: QFO degrades more slowly", "Banknote: both stay above 98%"]):
        r = rd(ds, "robustness_per_run.csv").groupby("sigma")[["qfo", "svm_rbf"]].agg(["mean", "std"])
        for k, c, mk, ls, nm in (("qfo", FOC, "o", "-", "QFO"), ("svm_rbf", CL, "s", "--", "SVM (RBF)")):
            ax.errorbar(r.index, r[(k, "mean")], yerr=r[(k, "std")], color=c, marker=mk, ms=3.5, ls=ls, lw=1.2, capsize=2)
            ax.text(r.index[-1] + 0.008, r[(k, "mean")].iloc[-1], nm, color=c, fontsize=8, va="center")
        ax.set_title(ttl); ax.set_xlabel("Noise SD (standardised units)"); ax.set_ylabel("Test accuracy (%)")
        ax.margins(0.06); ax.set_xlim(-0.01, 0.27)
    letter(axs[0], "a"); letter(axs[1], "b")
    fig.savefig(out / "figure6_robustness.png"); plt.close(fig)
    print("Figures written to", out)


if __name__ == "__main__":
    main()
