#!/usr/bin/env python3
"""
Redraw Figures 1-6 of the paper exactly as submitted to Quantum Machine Intelligence.

    python make_paper_figures.py                       # reads ./results and ./results_extra, writes ./paper_figures
    python make_paper_figures.py --results results --extra results_extra --out paper_figures

Writes FigN.png (300 dpi) and FigN.tif (600 dpi, LZW) for N = 1..6.
Figures 4 and 6 need results_extra/ (from qfo_extra.py).
"""
import argparse, json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results"); ap.add_argument("--extra", default="results_extra")
ap.add_argument("--out", default="paper_figures")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
rd = lambda p: pd.read_csv(os.path.join(a.results, p))
rx = lambda p: pd.read_csv(os.path.join(a.extra, p))

plt.rcParams.update({"font.family": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 10, "axes.labelsize": 10,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
                     "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42})
order = ["Logistic Regression", "SVM (RBF)", "Random Forest", "XGBoost", "Classical MLP", "Standard Quantum-Kernel SVM",
         "Fixed Multi-stage Quantum Kernel", "Trainable Quantum Kernel", "QFO (proposed)"]
short = {"Logistic Regression": "Logistic regression", "SVM (RBF)": "SVM (RBF)", "Random Forest": "Random forest",
         "XGBoost": "XGBoost", "Classical MLP": "MLP", "Standard Quantum-Kernel SVM": "Standard quantum kernel",
         "Fixed Multi-stage Quantum Kernel": "Fixed multi-stage kernel", "Trainable Quantum Kernel": "Trainable quantum kernel",
         "QFO (proposed)": "QFO (proposed)"}
CL, QC, FOC = "#4C72B0", "#8C8C8C", "#C44E52"; W_FULL, W_COL = 6.85, 3.31
col = lambda m: FOC if m == "QFO (proposed)" else (CL if order.index(m) < 5 else QC)
mark = lambda m: "D" if m == "QFO (proposed)" else ("o" if order.index(m) < 5 else "s")
rng = np.random.default_rng(0)

def letter(ax, s, dx=-0.18):
    ax.text(dx, 1.02, s, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")

def save(fig, name):
    fig.savefig(os.path.join(a.out, f"{name}.tif"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(os.path.join(a.out, f"{name}.png"), dpi=300); plt.close(fig); print("wrote", name)

# ---------------- Fig 1: framework schematic (no data)
fig, ax = plt.subplots(figsize=(W_FULL, 2.9)); ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")
def box(x, y, w, h, txt, fc="#F2F2F2", ec="#4D4D4D", fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, linespacing=1.25)
def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.8, color="#333333"))
yT, h = 25.5, 10
box(0.3, yT, 10.2, h, "Input\n$\\mathbf{x}\\in\\mathbb{R}^d$")
box(13.3, yT, 15.7, h, "Standardise,\nangle scaling\n$z=\\pi\\tanh(\\alpha\\tilde{x})$")
box(31.8, yT, 12.7, h, "Encoding\n$U_{\\mathrm{enc}}(\\mathbf{z})$\n$|\\psi_0\\rangle$", fc="#DCE6F2")
for x, nm, s in [(47.3, "Stage 1", "1"), (64.3, "Stage 2", "2"), (85.2, "Stage $T$", "T")]:
    box(x, yT, 14.4, h, f"{nm}\n$V(\\Theta_{s})$ + CNOT\n$|\\psi_{s}\\rangle$", fc="#E8DDF0")
ym = yT + h / 2
arrow(10.8, ym, 13.0, ym); arrow(29.3, ym, 31.5, ym); arrow(44.8, ym, 47.0, ym); arrow(62.0, ym, 64.0, ym)
ax.text(81.4, ym, "$\\cdots$", ha="center", va="center", fontsize=10); arrow(79.0, ym, 80.0, ym); arrow(82.8, ym, 84.9, ym)
ax.text(70.0, 38.3, "Orbit: each stage re-uploads $U_{\\mathrm{enc}}(\\mathbf{z})$", ha="center", fontsize=9, color="#4D4D4D")
yK, hk = 13.2, 7.2; kx = [38.15, 54.5, 71.5, 92.4]
for cx, lab in zip(kx, ["$K_0$", "$K_1$", "$K_2$", "$K_T$"]):
    box(cx - 5, yK, 10, hk, f"{lab}\nfidelity"); arrow(cx, yT - 0.4, cx, yK + hk + 0.4)
box(31, 0.8, 45, 8.2, "Softmax aggregation   $K_{\\mathrm{QFO}}=\\Sigma_{t}\\, w_t K_t$", fc="#F7E1E1", ec="#C44E52")
for cx in kx[:3]: arrow(cx, yK - 0.4, cx, 9.4)
arrow(92.4, yK - 0.4, 76.6, 7.0)
box(79.5, 0.8, 20.2, 8.2, "SVM classifier\n$\\hat{y}=\\mathrm{sign}(f(\\mathbf{x}))$"); arrow(76.4, 2.8, 79.2, 2.8)
save(fig, "Fig1")

# ---------------- Fig 2: test accuracy of all models (per run and five-run mean)
fig, axs = plt.subplots(1, 2, figsize=(W_FULL, 3.2), gridspec_kw=dict(wspace=0.12), sharey=True)
for ax, ds in zip(axs, ["magic", "banknote"]):
    per = rd(f"{ds}/per_run_metrics.csv")
    for i, m in enumerate(order):
        v = per[per.model == m].accuracy.values; y = len(order) - 1 - i
        ax.scatter(v, y + rng.uniform(-0.12, 0.12, len(v)), s=14, marker=mark(m), color=col(m), alpha=0.65, lw=0, zorder=2)
        ax.plot([v.mean()] * 2, [y - 0.3, y + 0.3], color=col(m), lw=2, zorder=3)
    ax.set_xlabel("Test accuracy (%)"); ax.grid(axis="y", color="#E5E5E5", lw=0.5, zorder=0); ax.set_ylim(-0.6, len(order) - 0.4)
axs[0].set_yticks(range(len(order))); axs[0].set_yticklabels([short[m] for m in order[::-1]])
axs[0].set_xlim(77, 90); axs[0].set_xticks([78, 80, 82, 84, 86, 88, 90]); axs[1].set_xlim(96.8, 100.5); axs[1].set_xticks([97, 98, 99, 100])
letter(axs[0], "a", -0.04); letter(axs[1], "b", -0.04)
save(fig, "Fig2")

# ---------------- Fig 3: QFO confusion matrices on MAGIC, one per run
cm = rd("magic/table_confusion_qfo.csv")
fig, axs = plt.subplots(1, 5, figsize=(W_FULL, 1.95), gridspec_kw=dict(wspace=0.12))
for ax, (_, r) in zip(axs, cm.iterrows()):
    M = np.array([[r.TN, r.FP], [r.FN, r.TP]]); ax.imshow(M, cmap="Blues", vmin=0, vmax=2000)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=9, color="white" if M[i, j] > 1000 else "black")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_yticklabels(["0", "1"] if ax is axs[0] else [])
    ax.set_xlabel(f"Predicted\nRun {int(r.run)}"); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
axs[0].set_ylabel("True class")
save(fig, "Fig3")

# ---------------- Fig 4: ablation on MAGIC (A1-A6 from results/, A4b, A7, A8 from results_extra/)
abl = rd("magic/ablation_per_run.csv"); abl["k"] = abl.config.str.split(":").str[0]
noent = rx("magic/ablation_noent_onefeature.csv").assign(k="A4b")
ent = rx("magic/entropy_reg_per_run.csv"); ent["k"] = np.where(ent.beta == 0.05, "A7", "A8")
allv = pd.concat([abl[["k", "accuracy"]], noent[["k", "accuracy"]], ent[["k", "accuracy"]]])
korder = ["A1", "A2", "A3", "A4", "A4b", "A5", "A6", "A7", "A8"]
lab = {"A1": "A1 Encoding only", "A2": "A2 Stages, uniform weights", "A3": "A3 Stages, trained weights only",
       "A4": "A4 No CNOT (features merged)", "A4b": "A4b No entanglement, 1 feature/qubit", "A5": "A5 Orbit depth T = 2",
       "A6": "A6 Complete QFO", "A7": "A7 Entropy penalty, β = 0.05", "A8": "A8 Entropy penalty, β = 0.2"}
fig, ax = plt.subplots(figsize=(4.0, 3.1))
for i, k in enumerate(korder):
    v = allv[allv.k == k].accuracy.values; y = len(korder) - 1 - i
    cc, mk = {"A6": (FOC, "D"), "A4": ("#B5651D", "^"), "A4b": ("#B5651D", "v"), "A7": ("#7B3294", "s"), "A8": ("#7B3294", "s")}.get(k, ("#6B6B6B", "o"))
    ax.scatter(v, y + rng.uniform(-0.12, 0.12, len(v)), s=14, marker=mk, color=cc, alpha=0.65, lw=0, zorder=2)
    ax.plot([v.mean()] * 2, [y - 0.3, y + 0.3], color=cc, lw=2, zorder=3)
ax.set_yticks(range(len(korder))); ax.set_yticklabels([lab[k] for k in korder[::-1]])
ax.set_xlabel("Test accuracy (%)"); ax.set_xlim(79, 87.6); ax.set_xticks(range(79, 88)); ax.grid(axis="y", color="#E5E5E5", lw=0.5, zorder=0)
save(fig, "Fig4")

# ---------------- Fig 5: learned aggregation weights
fig, ax = plt.subplots(figsize=(W_COL, 2.4))
for j, (ds, cc, nm, hatch) in enumerate((("magic", FOC, "MAGIC", None), ("banknote", "#9A9A9A", "Banknote", "///"))):
    hist = json.load(open(os.path.join(a.results, ds, "qfo_training_history.json")))
    Wt = np.array([v["weights"] for v in hist.values()]); xx = np.arange(Wt.shape[1]) + (j - 0.5) * 0.36
    ax.bar(xx, Wt.mean(0), width=0.34, color=cc, label=nm, hatch=hatch, edgecolor="black", lw=0.4)
    for row in Wt: ax.scatter(xx, row, s=5, color="black", zorder=3, lw=0)
ax.set_xticks(range(5)); ax.set_xlabel("Orbit stage $t$"); ax.set_ylabel("Learned weight $w_t$"); ax.set_ylim(0, 1.08); ax.legend(loc="upper left")
save(fig, "Fig5")

# ---------------- Fig 6: robustness to Gaussian input noise (QFO from results/, classical models from results_extra/)
fig, axs = plt.subplots(1, 2, figsize=(W_FULL, 2.9), gridspec_kw=dict(wspace=0.3))
sty = {"QFO": (FOC, "D", "-"), "SVM (RBF)": (CL, "o", "--"), "Random forest": ("#7B3294", "s", "-."), "XGBoost": ("#B5651D", "^", ":")}
for ax, ds in zip(axs, ["magic", "banknote"]):
    qq = rd(f"{ds}/robustness_per_run.csv").groupby("sigma").qfo.agg(["mean", "std"])
    c = rx(f"{ds}/robustness_classical_per_run.csv").groupby(["model", "sigma"]).accuracy.agg(["mean", "std"])
    for nm, s in {"QFO": qq, "SVM (RBF)": c.loc["SVM (RBF)"], "Random forest": c.loc["Random Forest"], "XGBoost": c.loc["XGBoost"]}.items():
        cc, mk, ls = sty[nm]
        ax.errorbar(s.index, s["mean"], yerr=s["std"], color=cc, marker=mk, ms=3.5, ls=ls, lw=1.2, capsize=2, label=nm)
    ax.set_xlabel("Noise standard deviation"); ax.set_ylabel("Test accuracy (%)"); ax.margins(0.06)
axs[0].legend(loc="lower left"); letter(axs[0], "a"); letter(axs[1], "b")
save(fig, "Fig6")
