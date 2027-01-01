#!/usr/bin/env python3
"""Draw every figure in paper.tex from the committed result files. No training, no typed values."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "paper", "figures")
BLUE, ORANGE, AQUA, INK, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#333333", "#dddddd"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "lines.linewidth": 1.6, "lines.markersize": 5, "pdf.fonttype": 42})


def read(*p):
    return pd.read_csv(os.path.join(REPO, *p))


def save(fig, name):
    fig.tight_layout(pad=0.5)
    fig.savefig(os.path.join(OUT, name), metadata={"CreationDate": None})
    plt.close(fig)


def lines(ax, x, series, ylabel, xlabel):
    """series: list of (label, values, colour, marker, linestyle); x positions are categorical."""
    for lab, y, c, m, ls in series:
        ax.plot(range(len(x)), y, color=c, marker=m, linestyle=ls, label=lab)
    ax.set_xticks(range(len(x)), [str(v) for v in x]); ax.set_ylabel(ylabel); ax.set_xlabel(xlabel)


def ablation():
    d = read("results", "stress_30seeds.csv")
    order = [("Control_A_Quantum_Bypassed", "Bypassed"), ("Control_B_Quantum_Frozen", "Frozen"), ("Full_HybridQNN", "Full")]
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.1))
    for ax, (col, lab) in zip(axes, [("Accuracy", "Accuracy (%)"), ("FPR", "False-positive rate (%)")]):
        data = [100 * d[d.Model == m][col].to_numpy() for m, _ in order]
        ax.boxplot(data, widths=0.5, medianprops={"color": BLUE, "linewidth": 1.6}, flierprops={"markersize": 2.5})
        ax.set_xticks([1, 2, 3], [s for _, s in order], rotation=35, ha="right"); ax.set_ylabel(lab); ax.grid(axis="x", visible=False)
    save(fig, "fig_ablation.pdf")


def novel():
    d = read("quantum", "results", "novel_family.csv")
    m = d.groupby(["dataset", "family", "k", "model"]).auc.mean().groupby(["k", "model"]).mean().unstack("model")
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    lines(ax, list(m.index), [("XGBoost", m.xgb, BLUE, "o", "-"), ("Full hybrid", m["full"], ORANGE, "s", "--"),
                               ("Matched classical", m["classical"], AQUA, "^", ":")], "Mean AUC over families", "Labelled examples of the held-out family")
    ax.legend(loc="lower right")
    save(fig, "fig_novel.pdf")


def fewshot():
    d = read("results", "qadv", "item3_fewshot.csv")
    m = d.groupby(["family", "k", "model"]).auc.mean().groupby(["k", "model"]).mean().unstack("model")
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    lines(ax, list(m.index), [("RBF SVM", m["RBF-SVM(8d,gamma=0.3)"], BLUE, "o", "-"), ("Quantum kernel", m["QuantumKernelSVM(8q)"], ORANGE, "s", "--"),
                              ("Logistic regression", m["LogReg(8d)"], AQUA, "^", ":")], "Mean AUC over families", "Labelled attack examples")
    ax.legend(loc="lower right")
    save(fig, "fig_fewshot.pdf")


def heldout():
    d = read("results", "qadv", "qstate_heldout.csv")
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    lines(ax, list(d.N), [("Best adaptive single-copy", d.adaptive32, BLUE, "o", "-"), ("Trained circuit", d.vqc, ORANGE, "s", "--"),
                          ("Helstrom bound", d.helstrom, AQUA, "^", ":")], "Error probability", "Copies of the received qubit")
    ax.legend(loc="upper right")
    save(fig, "fig_heldout.pdf")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in (ablation, novel, fewshot, heldout):
        f()
