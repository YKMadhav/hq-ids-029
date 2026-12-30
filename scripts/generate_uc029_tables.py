#!/usr/bin/env python3
"""Paper table and macros for the four-dataset benign-only run.

Reads uc029/kaggle_corrected/run_artifacts/results.csv and writes
paper/tab_uc029_multi.tex and paper/uc029_numbers.tex.
Aggregation: median over configurations within a (held group, seed) unit,
then median over units; datasets are never pooled.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "uc029/kaggle_corrected/run_artifacts/results.csv"
DATASETS = [("ciciot2023", "CIC IoT 2023"), ("cic2018", "CSE-CIC-IDS2018"),
            ("dapt2020", "DAPT 2020"), ("iot23", "IoT-23")]
ARMS = ["quantum_zz", "product_state_fidelity", "rbf", "laplacian", "isolation_forest"]


def build(results):
    r = results[results.status == "scored"]
    unit = r.groupby(["dataset", "arm", "target_fpr", "held_group", "seed"])[["recall", "realized_fpr"]].median()
    return unit.groupby(["dataset", "arm", "target_fpr"]).median(), unit


def outputs(results):
    table, unit = build(results)
    lines = [r"\begin{tabular}{llccccc}\hline",
             r"Dataset (groups) & Target & ZZ & Product & RBF & Laplacian & Iso.\ Forest\\\hline"]
    for key, name in DATASETS:
        groups = unit.loc[key].index.get_level_values("held_group").nunique()
        for target, label in ((0.001, r"0.1\%"), (0.01, r"1\%")):
            cells = " & ".join(
                f"{100 * table.loc[(key, a, target)].recall:.1f} ({100 * table.loc[(key, a, target)].realized_fpr:.2f})"
                for a in ARMS)
            lines.append(f"{name} ({groups}) & {label} & {cells}\\\\")
    lines.append(r"\hline\end{tabular}")

    g = unit.groupby(["dataset", "arm", "target_fpr", "held_group"]).recall.median()
    diff = g.loc["ciciot2023", "quantum_zz", 0.01] - g.loc["ciciot2023", "laplacian", 0.01]
    attacks = results[results.dataset == "ciciot2023"].held_group.nunique()
    macros = {"ucFamilies": attacks,
              "ucLapWins": int((diff < -0.01).sum()), "ucZzWins": int((diff > 0.01).sum()),
              "ucZzRecall": f"{100 * table.loc[('ciciot2023', 'quantum_zz', 0.01)].recall:.1f}",
              "ucLapRecall": f"{100 * table.loc[('ciciot2023', 'laplacian', 0.01)].recall:.1f}",
              "ucOtherMax": f"{100 * max(table.loc[(k, a, 0.01)].recall for k, _ in DATASETS[1:] for a in ARMS):.1f}"}
    tex = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items())
    return "\n".join(lines) + "\n", tex


def main():
    table, macros = outputs(pd.read_csv(RESULTS))
    (ROOT / "paper/tab_uc029_multi.tex").write_text(table)
    (ROOT / "paper/uc029_numbers.tex").write_text(macros)
    print(table, macros, sep="\n")


if __name__ == "__main__":
    main()
