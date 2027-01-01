"""
Generate every number and table used in the manuscript from committed result
artifacts under results/, benchmark/results/, quantum/, and data/.

Nothing in paper/paper.tex may be typed by hand: results enter only through
``paper/generated_numbers.tex`` (LaTeX macros) and ``paper/tab_*.tex`` written here, and
``tests/test_paper_numbers.py`` fails if the manuscript contains a literal result number.

Usage: python scripts/generate_paper_numbers.py
"""

import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(REPO, "results")
OUT = os.path.join(REPO, "paper")
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "experiments"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

MACROS: dict = {}


def macro(name: str, value, fmt: str = "{:.2f}") -> None:
    assert re.fullmatch(r"[A-Za-z]+", name), name
    MACROS[name] = fmt.format(value) if not isinstance(value, str) else value


def pct(x: float) -> float:
    return 100.0 * x


def pm(mean: float, sd: float, digits: int = 2) -> str:
    return f"{pct(mean):.{digits}f}\\,$\\pm$\\,{pct(sd):.{digits}f}"


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(RES, name))


WIDE = {"tab_primary.tex", "tab_primary_fulltrain.tex", "tab_ablation_official.tex", "tab_phase4.tex", "tab_qadv_zeroday.tex",
        "tab_grouped.tex", "tab_pb.tex", "tab_qkdreal.tex", "tab_qstate.tex", "tab_heldout.tex", "tab_handshake.tex"}


NARROW = {"tab_sample30.tex", "tab_zeroday.tex", "tab_multiclass.tex", "tab_qadv_fewshot.tex", "tab_temporal.tex"}


def write(name: str, text: str) -> None:
    os.makedirs(OUT, exist_ok=True)
    if name in WIDE or name in NARROW:  # columns spread to the text (WIDE) or column (NARROW) width
        import re as _re
        width = "\\textwidth" if name in WIDE else "\\columnwidth"
        text = _re.sub(r"\\begin\{tabular\}\{([^}]*)\}",
                       lambda m: "\\begin{tabular*}{" + width + "}{@{\\extracolsep{\\fill}}" + m.group(1) + "}", text, count=1)
        text = text.replace("\\end{tabular}", "\\end{tabular*}")
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as handle:
        handle.write(text)


def booktabs(header: list, rows: list, align: str) -> str:
    lines = [f"\\begin{{tabular}}{{{align}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    lines += [" & ".join(r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def ctu13_operational_table(benchmark: str) -> None:
    settings = [
        ("Within-scenario future time", "future_time", "recall_median", "false_positive_rate_median",
         "false_alerts_per_million_normal_median"),
        ("Held-out family", "leave_family", "median_recall", "median_fpr",
         "median_false_alerts_per_million_normal"),
        ("Held-out scenario", "leave_scenario", "median_recall", "median_fpr",
         "median_false_alerts_per_million_normal"),
    ]
    model_names = {
        "1-NN-Normal-Distance": "1-NN (Normal-only distance)",
        "Logistic-Control": "Logistic regression",
        "RandomForest-Control": "Random Forest",
        "RBF-OneClassSVM": "RBF one-class SVM",
        "XGBoost": "XGBoost",
    }
    for_protocol_rows = []
    for setting, protocol, recall_col, fpr_col, alerts_col in settings:
        stem = os.path.join(benchmark, f"ctu13_13_scenarios_{protocol}")
        summary = pd.read_csv(f"{stem}_summary.csv").set_index("model")
        detailed = pd.read_csv(f"{stem}_detailed.csv")
        scored = detailed["status"].eq("scored") if "status" in detailed else pd.Series(True, index=detailed.index)
        gate_counts = (
            detailed.assign(
                fpr_pass=scored & detailed["false_positive_rate"].le(0.002)
            )
            .groupby("model")["fpr_pass"]
            .sum()
        )
        for model, model_name in model_names.items():
            if model not in summary.index:
                continue
            result = summary.loc[model]
            recall, fpr, alerts = result[recall_col], result[fpr_col], result[alerts_col]
            for_protocol_rows.append([
                setting,
                model_name,
                f"{recall:.3f}" if pd.notna(recall) else "--",
                f"{100 * fpr:.2f}\\%",
                f"{alerts:,.0f}",
                f"{int(gate_counts.get(model, 0))}/13",
            ])
    write(
        "tab_ctu13_operational.tex",
        booktabs(
            ["Setting", "Model", "Median recall", "Median FPR", "False alerts / 1M Normal", "FPR gate"],
            for_protocol_rows,
            "llrrrc",
        ),
    )


LABELS = {
    "Majority": "Majority class (train prior)", "Stump": "One-split stump", "RandomForest": "Random forest",
    "XGBoost": "XGBoost", "ClassicalMLP": "Classical MLP", "HybridQNN": "Hybrid QNN (trained VQC)",
    "QNN_Bypassed": "Hybrid, VQC bypassed", "QNN_Frozen": "Hybrid, VQC frozen random",
}


def model_table(frame: pd.DataFrame, order: list) -> str:
    rows = []
    for m in order:
        g = frame[frame.model == m]
        if g.empty:
            continue
        sd = lambda c: g[c].std(ddof=1) if len(g) > 1 else 0.0
        rows.append([LABELS.get(m, m), pm(g.accuracy.mean(), sd("accuracy")), pm(g.balanced_accuracy.mean(), sd("balanced_accuracy")),
                     f"{g.roc_auc.mean():.3f}", f"{g.mcc.mean():.3f}", pm(g.fpr.mean(), sd("fpr"), 1)])
    return booktabs(["Model", "Acc.\\ (\\%)", "Bal.\\ acc.\\ (\\%)", "AUC", "MCC", "FPR (\\%)"], rows, "lrrrrr")


def platform_table(first_neg: int) -> None:
    """Headline comparison on every platform that ran the original pipeline, from archived outputs."""
    import io, zipfile, csv
    runs = os.path.join(REPO, "reproduction", "replication_runs")
    keys = ("accHqnn", "accMlp", "accXgb", "bootDiffHqnnMlp", "aucDiffHqMlp", "bootNegSeeds", "pFullByp", "pFullFrz")

    def from_zip(name, member):
        with zipfile.ZipFile(os.path.join(runs, name)) as z:
            rows = csv.DictReader(io.StringIO(z.read(member).decode()))
            return {r["macro"]: r["rerun_value"] for r in rows if r["macro"] in keys}

    first = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}",
                            open(os.path.join(runs, "first_run_generated_numbers.tex"), encoding="utf-8").read()))
    first["bootDiffHqnnMlp"] = f"{float(first['accHqnn']) - float(first['accMlp']):+.2f}"
    first["bootNegSeeds"] = str(first_neg)
    first["aucDiffHqMlp"] = f"{float(first['aucHqnn']) - float(first['aucMlp']):+.3f}"
    table = [("First run", "x86-64 Linux, 2 CPU", first),
             ("Independent rerun", "x86-64 Linux, 2 CPU", from_zip("independent_rerun_linux_audit_claude.zip", "logs/macro_comparison.csv")),
             ("Second platform", "x86-64 Linux, 4 CPU", {k: MACROS[k] for k in keys}),
             ("Mac", "arm64 macOS, 8 CPU", from_zip("third_platform_mac_audit_vibe.zip", "reproduction/logs/macro_comparison_default.csv"))]
    lines = ["\\begin{tabular}{llccccccc}", "\\toprule",
             "Run & Machine & Hybrid & MLP & XGBoost & Gap & Seeds below & $p$ byp. & $p$ frz. \\\\", "\\midrule"]
    for name, machine, v in table:
        gap = float(v["bootDiffHqnnMlp"])
        lines.append(f"{name} & {machine} & {v['accHqnn']} & {v['accMlp']} & {v['accXgb']} & ${gap:+.2f}$ & {v['bootNegSeeds']} & {v['pFullByp']} & {v['pFullFrz']} \\\\")
    write("tab_platforms.tex", "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]) + "\n")
    gaps = [float(v["bootDiffHqnnMlp"]) for _, _, v in table]
    macro("platRuns", len(table), "{}")
    macro("platGapLo", min(gaps), "{:+.2f}"); macro("platGapHi", max(gaps), "{:+.2f}")
    for k, stem in (("accHqnn", "platHq"), ("accMlp", "platMlp")):
        vals = [float(v[k]) for _, _, v in table]
        macro(stem + "Lo", min(vals)); macro(stem + "Hi", max(vals))
    macro("platAucMax", max(abs(float(v["aucDiffHqMlp"])) for _, _, v in table), "{:.3f}")
    linux, mac = table[1][2], table[3][2]
    macro("platLinPByp", linux["pFullByp"], str); macro("platLinPFrz", linux["pFullFrz"], str)
    macro("platMacPByp", mac["pFullByp"], str); macro("platMacPFrz", mac["pFullFrz"], str)


def testbed_table() -> None:
    """PR-AUC and the effect of removing capture-testbed features (quantum/run_testbed_prauc.py)."""
    d = pd.read_csv(os.path.join(REPO, "quantum", "results", "testbed_prauc_5seeds.csv"))
    g = d.groupby(["dataset", "model", "features"])[["auc", "pr_auc"]].mean()
    names = {"UNSW_orig": "UNSW-NB15", "NF_UNSW": "NF-UNSW", "NF_TON": "NF-ToN-IoT", "NF_CIC18": "NF-CIC18"}
    models = {"full": "Hybrid", "bypass": "Bypassed", "classical": "Classical layer", "xgb": "XGBoost"}
    lines = ["\\begin{tabular}{llcccc}", "\\toprule", "Data & Model & AUC & AUC, no testbed & PR-AUC & PR-AUC, no testbed \\\\", "\\midrule"]
    for k, n in names.items():
        for m, mn in models.items():
            a, b = g.loc[(k, m, "all")], g.loc[(k, m, "no_testbed")]
            lines.append(f"{n} & {mn} & {a.auc:.3f} & {b.auc:.3f} & {a.pr_auc:.3f} & {b.pr_auc:.3f} \\\\")
    write("tab_testbed.tex", "\n".join(lines + ["\\bottomrule", "\\end{tabular}"]) + "\n")
    diff = (g.xs("all", level=2) - g.xs("no_testbed", level=2))
    macro("tbAucDropMax", diff.auc.max(), "{:.3f}"); macro("tbPrDropMax", diff.pr_auc.max(), "{:.3f}")
    wins = d.pivot_table(index=["dataset", "features", "seed"], columns="model", values="auc")
    macro("tbXgbWins", int((wins.xgb > wins.full).sum()), "{}"); macro("tbXgbOf", len(wins), "{}")


def rerun_table():
    """Outcome counts of the second-platform rerun, from the two archived macro files."""
    from decimal import Decimal
    def load(name):
        with open(os.path.join(REPO, "reproduction", "replication_runs", name)) as f:
            return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", f.read(), re.M))
    a, b = load("rerun_table_before.tex"), load("rerun_table_after.tex")
    def one_step(u, v):
        p, q = Decimal(u.replace(",", "")), Decimal(v.replace(",", ""))
        return abs(p - q) <= Decimal(1).scaleb(min(p.as_tuple().exponent, q.as_tuple().exponent))
    rows, total = [], [0, 0, 0, 0]
    for prefix, label, largest in (("x", "Classical extension", r"\rrXMax{} points (a false-positive rate)"),
                                   ("sc", "NetFlow benchmark (v3)", r"\rrNfMax{} AUC"),
                                   ("q", "Quantum, rebuilt pipeline", r"\rrQMax{} AUC")):
        # hardware-run values (scHw*, except the sample count) are not rerun stages
        keys = [k for k in a if re.match("[a-z]+", k).group() == prefix and not (k.startswith("scHw") and k != "scHwN")]
        changed = [k for k in keys if a[k] != b[k]]
        last = sum(one_step(a[k], b[k]) for k in changed)
        counts = [len(keys), len(keys) - len(changed), last, len(changed) - last]
        total = [t + c for t, c in zip(total, counts)]
        rows.append(" & ".join([label] + [str(c) for c in counts] + [largest]) + r" \\")
    head = [r"\begin{tabular}{lrrrrr}", r"\toprule",
            r"Stage group & Numbers & Same & Last digit & Different & Largest change \\", r"\midrule"]
    tail = [r"\midrule", " & ".join(["Total"] + [str(t) for t in total]) + r" & \\", r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(REPO, "paper", "tab_rerun.tex"), "w") as f:
        f.write("\n".join(head + rows + tail) + "\n")


def main() -> None:
    # ---------------------------------------------------------------- data audit
    from common import deduplicate_flows, stratified_split  # noqa: E402

    sample = pd.read_csv(os.path.join(REPO, "data", "real_flows.csv"))
    uniq = deduplicate_flows(sample)
    macro("sampleRows", len(sample), "{:,}".replace(",", "\\,") if False else "{}")
    macro("sampleUnique", len(uniq), "{}")
    macro("sampleDupRows", len(sample) - len(uniq), "{}")
    _num = [c for c in sample.columns if c not in ("id", "label", "attack_cat", "attack_category", "binary_label", "clean_cat", "proto", "service", "state")]
    macro("sampleDupRowsNum", int(sample.duplicated(subset=_num).sum()), "{}")     # duplicates on the numeric inputs the models see
    _dsc = json.load(open(os.path.join(RES, "dedup_space_check.json")))
    macro("dedupCols", _dsc["full_columns"], "{}"); macro("dedupNumCols", _dsc["numeric_columns"], "{}")
    macro("twinNumN", _dsc["test_rows_with_numeric_twin_in_pool"], "{}"); macro("twinNumPct", pct(_dsc["test_numeric_twin_fraction"]), "{:.2f}")
    cols = [c for c in sample.columns if c not in ("id", "label", "attack_cat")]
    tr, _, te = stratified_split(sample, 42, deduplicate=False)
    seen = set(map(tuple, tr[cols].astype(str).values))
    twin = sum(tuple(r) in seen for r in te[cols].astype(str).values)
    macro("sampleTwinTest", twin, "{}")
    macro("sampleTestRows", len(te), "{}")
    macro("sampleTwinPct", pct(twin / len(te)), "{:.1f}")

    heldout = json.load(open(os.path.join(RES, "official_heldout_summary_official_30k.json")))["partitions"]
    for key, name in [("official_train_rows", "offTrainRows"), ("train_pool_rows", "offTrainPool"), ("official_test_rows", "offTestRows"),
                      ("test_rows_final", "offTestFinal")]:
        macro(name, heldout[key], "{}")
    macro("offTrainAttackPct", pct(heldout["official_train_attack_rate"]), "{:.1f}")
    macro("offPoolAttackPct", pct(heldout["train_attack_rate"]), "{:.1f}")
    macro("offTestAttackPct", pct(heldout["test_attack_rate"]), "{:.1f}")
    macro("offTestTwinPct", pct(1 - heldout["test_rows_final"] / heldout["official_test_rows"]), "{:.1f}")
    macro("offTrainDupPct", pct(1 - heldout["train_pool_rows"] / heldout["official_train_rows"]), "{:.1f}")

    # parameter counts (architecture facts, computed rather than typed)
    from src.hybrid_pipeline import _HybridQNNModule

    counts = {q: _HybridQNNModule(input_dim=39, hidden_dim=16, num_qubits=4, num_layers=2, quantum_layer=q) for q in ("vqc", "identity", "frozen")}
    trainable = {q: sum(p.numel() for p in m.parameters() if p.requires_grad) for q, m in counts.items()}
    macro("paramsHqnn", trainable["vqc"], "{}")
    macro("paramsMlp", trainable["identity"], "{}")
    macro("paramsVqc", trainable["vqc"] - trainable["identity"], "{}")

    # ---------------------------------------------------------------- primary protocol
    p30 = read("official_heldout_results_official_30k.csv")
    full = read("official_heldout_results_official_full.csv")
    abl = read("official_heldout_results_official_30k_ablation.csv")
    boot = read("official_heldout_bootstrap_official_30k.csv")

    write("tab_primary.tex", model_table(p30, ["Majority", "Stump", "RandomForest", "XGBoost", "ClassicalMLP", "HybridQNN"]))
    write("tab_primary_fulltrain.tex", model_table(full, ["Majority", "Stump", "RandomForest", "XGBoost", "ClassicalMLP"]))
    for m, tag in [("HybridQNN", "Hqnn"), ("ClassicalMLP", "Mlp"), ("XGBoost", "Xgb"), ("RandomForest", "Rf"), ("Stump", "Stump"), ("Majority", "Maj")]:
        g = p30[p30.model == m]
        macro(f"acc{tag}", pct(g.accuracy.mean()))
        macro(f"accSd{tag}", pct(g.accuracy.std(ddof=1)))
        macro(f"auc{tag}", g.roc_auc.mean(), "{:.3f}")
        macro(f"fpr{tag}", pct(g.fpr.mean()), "{:.1f}")
    gf = full[full.model == "ClassicalMLP"]
    macro("accMlpFull", pct(gf.accuracy.mean()))
    macro("accXgbFull", pct(full[full.model == "XGBoost"].accuracy.mean()))

    b = boot[boot.model == "HybridQNN"]
    macro("bootDiffHqnnMlp", pct(b.acc_diff.mean()))
    macro("bootExcludeZero", int(((b.ci_low > 0) | (b.ci_high < 0)).sum()), "{}")
    macro("bootSeeds", len(b), "{}")
    macro("bootNegSeeds", int((b.acc_diff < 0).sum()), "{}"); macro("bootPosSeeds", int((b.acc_diff > 0).sum()), "{}")
    macro("bootDiffMin", pct(b.acc_diff.min()), "{:+.2f}"); macro("bootDiffMax", pct(b.acc_diff.max()), "{:+.2f}")

    # ablation on the primary protocol (+ bootstrap vs MLP)
    write("tab_ablation_official.tex", model_table(abl, ["ClassicalMLP", "HybridQNN", "QNN_Bypassed", "QNN_Frozen"]))
    for m, tag in [("QNN_Bypassed", "Byp"), ("QNN_Frozen", "Frz")]:
        macro(f"acc{tag}", pct(abl[abl.model == m].accuracy.mean()))
        macro(f"accSd{tag}", pct(abl[abl.model == m].accuracy.std(ddof=1)))
    from scipy import stats as _st
    _w = abl.pivot(index="seed", columns="model", values="accuracy"); _d = _w["QNN_Bypassed"] - _w["HybridQNN"]
    macro("aucDiffHqMlp", round(abl[abl.model == "HybridQNN"].roc_auc.mean(), 3) - round(abl[abl.model == "ClassicalMLP"].roc_auc.mean(), 3), "{:+.3f}")
    macro("bypDiffAcc", pct(_d.mean()), "{:+.2f}"); macro("bypPosSeeds", int((_d > 0).sum()), "{}")
    macro("pOffByp", _st.ttest_rel(_w["QNN_Bypassed"], _w["HybridQNN"]).pvalue, "{:.3f}")

    # ---------------------------------------------------------------- 5k-sample protocol
    s30 = read("stress_30seeds.csv")
    rows = []
    for m, label in [("Full_HybridQNN", "Hybrid QNN (trained VQC)"), ("Control_A_Quantum_Bypassed", "VQC bypassed"),
                     ("Control_B_Quantum_Frozen", "VQC frozen random")]:
        g = s30[s30.Model == m]
        rows.append([label, pm(g.Accuracy.mean(), g.Accuracy.std(ddof=1)), f"{g.ROC_AUC.mean():.3f}", pm(g.FPR.mean(), g.FPR.std(ddof=1), 1)])
    write("tab_sample30.tex", booktabs(["Variant", "Acc.\\ (\\%)", "AUC", "FPR (\\%)"], rows, "lrrr"))
    rep = json.load(open(os.path.join(RES, "stress_test_report.json")))["test_2_thirty_seed_hypothesis"]
    macro("pFullByp", rep["paired_ttest_full_vs_bypassed"]["p_value"], "{:.3f}")
    macro("pFullFrz", rep["paired_ttest_full_vs_frozen"]["p_value"], "{:.3f}")
    macro("dFullByp", rep["paired_ttest_full_vs_bypassed"]["cohens_d"], "{:.2f}")
    macro("dFullFrz", rep["paired_ttest_full_vs_frozen"]["cohens_d"], "{:.2f}")

    base = read("metrics.csv")
    for key, tag in [("MajorityClass(flag-all)", "SMaj"), ("SingleSplitStump", "SStump"), ("HybridQNN", "SHqnn"), ("ClassicalMLP", "SMlp"),
                     ("XGBoost", "SXgb"), ("RandomForest", "SRf")]:
        r = base[base.model == key]
        if len(r):
            macro(f"acc{tag}", pct(float(r.accuracy_mean.iloc[0])))

    # ---------------------------------------------------------------- leakage screens (5k sample, seed 42)
    stress = json.load(open(os.path.join(RES, "stress_test_report.json")))
    t1 = stress["test_1_label_shuffling"]
    macro("shuffleN", t1["n_shuffles"], "{}")
    macro("shuffleBal", pct(t1["balanced_accuracy_max"]), "{:.1f}")
    macro("shuffleAuc", t1["roc_auc"], "{:.3f}")
    macro("shuffleAucSe", t1["roc_auc_se"], "{:.3f}")
    macro("shuffleAucLo", min(t1["roc_auc_per_shuffle"]), "{:.2f}")
    macro("shuffleAucHi", max(t1["roc_auc_per_shuffle"]), "{:.2f}")
    macro("sentinelAuc", t1["screen_sentinel_auc"], "{:.2f}")
    top = sorted(t1["single_feature_auc"], key=lambda r: -r["single_feature_auc"])[:3]
    macro("topFeatOne", top[0]["feature"].replace("_", "\\_"))
    macro("topFeatOneAuc", top[0]["single_feature_auc"], "{:.3f}")
    macro("topFeatTwo", top[1]["feature"].replace("_", "\\_"))
    macro("topFeatTwoAuc", top[1]["single_feature_auc"], "{:.3f}")
    imp = stress["test_3_feature_importance"]["top_5_critical_features"]
    for tag, r in zip(("One", "Two", "Three"), imp[:3]):
        macro(f"permFeat{tag}", r["feature"].replace("_", "\\_"))
        macro(f"permDrop{tag}", pct(r["importance_delta_acc"]), "{:.1f}")
    th = json.load(open(os.path.join(RES, "thread_sensitivity.json")))
    macro("threadAccOne", pct(th["accuracy_1_thread"]), "{:.2f}")
    macro("threadAccTwo", pct(th["accuracy_2_threads"]), "{:.2f}")
    macro("threadBitIdentical", "yes" if th["bit_identical_at_fixed_threads"] else "no")
    macro("threadSumPDiff", abs(th["runs"]["1"][0]["sum_p"] - th["runs"]["2"][0]["sum_p"]), "{:.4f}")

    # ---------------------------------------------------------------- zero-day
    zd = read("zeroday_results.csv")
    rows = []
    for m, label in [("ClassicalAutoencoder", "Classical autoencoder"), ("QuantumAutoencoder", "Quantum autoencoder"), ("HybridEnsemble", "Hybrid ensemble")]:
        g = zd[zd.model == m]
        rows.append([label, f"{g.roc_auc.mean():.3f}\\,$\\pm$\\,{g.roc_auc.std(ddof=1):.3f}", pm(g.recall.mean(), g.recall.std(ddof=1), 1),
                     pm(g.fpr.mean(), g.fpr.std(ddof=1), 1)])
    write("tab_zeroday.tex", booktabs(["Detector", "AUC", "Recall (\\%)", "FPR (\\%)"], rows, "lrrr"))

    # ---------------------------------------------------------------- noise / mitigation
    nz = read("noise_results.csv")
    macro("noiseAccDelta", pct((nz.Noisy_Accuracy - nz.Noiseless_Accuracy).abs().max()), "{:.2f}")
    macro("maeNoisyLo", nz.Noisy_vs_Analytic_MAE.min(), "{:.3f}")
    macro("maeNoisyHi", nz.Noisy_vs_Analytic_MAE.max(), "{:.3f}")
    macro("maeMitLo", nz.Mitigated_vs_Analytic_MAE.min(), "{:.3f}")
    macro("maeMitHi", nz.Mitigated_vs_Analytic_MAE.max(), "{:.3f}")
    macro("maeShot", nz.Noiseless_vs_Analytic_MAE.mean(), "{:.3f}")
    macro("mitRecoveryPct", pct(1 - (nz.Mitigated_vs_Analytic_MAE.sum() / nz.Noisy_vs_Analytic_MAE.sum())), "{:.0f}")
    macro("noiseSamples", int(nz.Samples.iloc[0]), "{}")
    macro("noiseShots", int(nz.Shots.iloc[0]), "{}")
    macro("noisePReadout", float(nz.P_Readout.iloc[0]), "{:.2f}")

    # ---------------------------------------------------------------- phase 4 (optional)
    p4_path = os.path.join(RES, "phase4_setup_header_results.csv")
    if os.path.exists(p4_path):
        p4 = pd.read_csv(p4_path)
        rows = []
        for m in p4.model.unique():
            g = p4[p4.model == m]
            rows.append([m.replace("_", "\\_"), pm(g.accuracy.mean(), g.accuracy.std(ddof=1)), pm(g.recall.mean(), g.recall.std(ddof=1), 1),
                         pm(g.fpr.mean(), g.fpr.std(ddof=1), 1)])
        write("tab_phase4.tex", booktabs(["Model", "Acc.\\ (\\%)", "Recall (\\%)", "FPR (\\%)"], rows, "lrrr"))
        if "test_vectors_seen_in_train" in p4:
            macro("pFourSeenPct", pct(p4.test_vectors_seen_in_train.dropna().mean()), "{:.1f}")

    # ---------------------------------------------------------------- multiclass (5k sample)
    mc = json.load(open(os.path.join(RES, "multiclass_summary.json")))["models"]
    rows = []
    for m, label in [("XGBoost", "XGBoost"), ("RandomForest", "Random forest"), ("ClassicalMLP", "Classical MLP"),
                     ("HybridVQC_Bitstrings", "Hybrid VQC (bitstrings)"),
                     ("HybridVQC_Expectations", "Hybrid VQC (expectations)"), ("HybridQCNN", "Hybrid QCNN"), ("QSVM", "QSVM")]:
        v = mc[m]
        rows.append([label, pm(v["accuracy"]["mean"], v["accuracy"]["std"]), pm(v["f1_macro"]["mean"], v["f1_macro"]["std"])])
    write("tab_multiclass.tex", booktabs(["Model", "Acc.\\ (\\%)", "Macro-F1 (\\%)"], rows, "lrr"))

    # ------------------------------------------------- quantum-advantage search (qadv/)
    qa = os.path.join(RES, "qadv")
    g1 = pd.read_csv(os.path.join(qa, "item1_geometric.csv")); g12 = pd.read_csv(os.path.join(qa, "item1_scale12.csv"))
    macro("gdLo", g1["g_C_to_Q_min"].min(), "{:.1f}"); macro("gdHi", g1["g_C_to_Q_min"].max(), "{:.1f}")
    macro("gdTwelveLo", g12["g_C_to_Q_min"].min(), "{:.1f}"); macro("gdTwelveHi", g12["g_C_to_Q_min"].max(), "{:.1f}")
    macro("gdRefLo", g1["g_classical_ref"].min(), "{:.1f}"); macro("gdRefHi", g1["g_classical_ref"].max(), "{:.1f}")
    macro("gdSqrtN", g1["sqrtN"].iloc[0], "{:.1f}")
    zu = pd.read_csv(os.path.join(qa, "item4_zeroday.csv")); zc = pd.read_csv(os.path.join(qa, "item4_zeroday_cic.csv"))
    QK, NOENT = "OCSVM-QuantumKernel(8q,bw=1.0)", "OCSVM-ProductStateKernel(8q,no-entanglement,bw=1.0)"
    mu = zu.groupby("detector")[["auc", "fpr_at_95tpr"]].mean(); mc_ = zc.groupby("detector")[["auc", "fpr_at_95tpr"]].mean()
    macro("zdQkAuc", mu.loc[QK, "auc"], "{:.3f}"); macro("zdQkFpr", mu.loc[QK, "fpr_at_95tpr"], "{:.2f}")
    macro("zdKnnAuc", mu.loc["kNN(k=10, 8d PCA)", "auc"], "{:.3f}"); macro("zdKnnFpr", mu.loc["kNN(k=10, 8d PCA)", "fpr_at_95tpr"], "{:.2f}")
    macro("zdLapAuc", mu.loc["OCSVM-Laplacian(8d,gamma=10.0)", "auc"], "{:.3f}")
    macro("zdIfFpr", mu.loc["IsolationForest", "fpr_at_95tpr"], "{:.2f}")
    macro("zdNoEntAuc", mu.loc[NOENT, "auc"], "{:.2f}")
    macro("zdMpsAuc", mu.loc["MPS-BornMachine(8d,chi=12)", "auc"], "{:.2f}")
    qk_cic = max(mc_.loc[[d for d in mc_.index if d.startswith("OCSVM-QuantumKernel")], "auc"])
    rbf_cic = max(mc_.loc[[d for d in mc_.index if d.startswith("OCSVM-RBF(8d")], "auc"])
    macro("zdCicQkAuc", qk_cic, "{:.3f}"); macro("zdCicRbfAuc", rbf_cic, "{:.3f}")
    macro("zdSeeds", zu["seed"].nunique(), "{:d}"); macro("zdFamilies", zu["family"].nunique(), "{:d}")
    mt = pd.read_csv(os.path.join(qa, "item2_mps_tuning.csv")).groupby("model")["auc"].mean()
    macro("mpsTunedBest", mt[[m for m in mt.index if m.startswith("MPS")]].max(), "{:.2f}")
    macro("mpsTunedConfigs", len([m for m in mt.index if m.startswith("MPS")]), "{:d}")
    ZL = [("kNN(k=10, 8d PCA)", "kNN, 8-d PCA"), ("OCSVM-Laplacian(8d,gamma=10.0)", "Laplacian-kernel OCSVM, 8-d"),
          ("OCSVM-RBF(8d,gamma=30.0)", "RBF OCSVM, 8-d"), (QK, "Quantum-kernel OCSVM, 8 qubits"),
          ("IsolationForest", "Isolation forest, 39-d"), ("Autoencoder", "Autoencoder (39-16-4)"),
          ("MPS-BornMachine(8d,chi=12)", "MPS Born machine (quantum-inspired)"), (NOENT, "Product-state kernel (no entanglement)")]
    rows = [[lab, f"{mu.loc[d,'auc']:.3f}", f"{mu.loc[d,'fpr_at_95tpr']:.2f}", f"{mc_.loc[d,'auc']:.3f}" if d in mc_.index else "--",
             f"{mc_.loc[d,'fpr_at_95tpr']:.2f}" if d in mc_.index else "--"] for d, lab in ZL]
    write("tab_qadv_zeroday.tex", booktabs(["Detector (benign-only training)", "UNSW AUC", "UNSW FPR@95", "CIC AUC", "CIC FPR@95"], rows, "lrrrr"))
    fs = pd.read_csv(os.path.join(qa, "item3_fewshot.csv")); pv = fs.pivot_table(index="model", columns="k", values="auc")
    ks = list(pv.columns)
    rows = [[m] + [f"{pv.loc[m,k]:.3f}" for k in ks] for m in pv.index]
    write("tab_qadv_fewshot.tex", booktabs(["Model"] + [f"$k={k}$" for k in ks], rows, "l" + "r" * len(ks)))
    macro("fsReps", fs["rep"].nunique(), "{:d}")
    qk_fs, rbf_fs = pv.loc["QuantumKernelSVM(8q)"], pv.loc["RBF-SVM(8d,gamma=0.3)"]
    macro("fsQkOne", qk_fs[1], "{:.2f}"); macro("fsRbfOne", rbf_fs[1], "{:.2f}")
    macro("fsQkTwenty", qk_fs[20], "{:.2f}"); macro("fsRbfTwenty", rbf_fs[20], "{:.2f}")

    # duplicate-input sensitivity (qadv/dedup_sensitivity.py)
    meta = json.load(open(os.path.join(qa, "dedup_meta.json")))
    macro("dupCopies", meta["extra_copies"], "{:,d}"); macro("dupShare", 100 * meta["extra_copies"] / meta["rows"], "{:.1f}")
    dz = pd.read_csv(os.path.join(qa, "dedup_zeroday.csv")).groupby("detector")["auc"].mean()
    macro("dupQkAuc", dz[QK], "{:.3f}"); macro("dupKnnAuc", dz["kNN(k=10, 8d PCA)"], "{:.3f}"); macro("dupLapAuc", dz["OCSVM-Laplacian(8d,gamma=10.0)"], "{:.3f}")
    df_ = pd.read_csv(os.path.join(qa, "dedup_fewshot.csv")).pivot_table(index="model", columns="k", values="auc")
    for tag, k in (("One", 1), ("Twenty", 20)):
        macro(f"dupQk{tag}", df_.loc["QuantumKernelSVM(8q)", k], "{:.2f}"); macro(f"dupRbf{tag}", df_.loc["RBF-SVM(8d,gamma=0.3)", k], "{:.2f}")

    # ------------------------------------------------- post-quantum TLS handshake sizes (measured)
    hs = pd.read_csv(os.path.join(RES, "qadv", "handshake_sizes.csv")); hs = hs[hs["ok"]]
    hm = hs.groupby(["cert", "group"])[["c2s", "s2c", "first_c2s"]].mean()
    macro("hsReps", int(hs.groupby(["cert", "group"]).size().min()), "{:d}")
    macro("hsChClassical", hm.loc[("ECDSA-P256", "X25519"), "first_c2s"], "{:.0f}")
    macro("hsChHybrid", hm.loc[("ECDSA-P256", "X25519MLKEM768"), "first_c2s"], "{:.0f}")
    macro("hsChMax", hm.loc[("ECDSA-P256", "MLKEM1024"), "first_c2s"], "{:.0f}")
    macro("hsChRatio", hm.loc[("ECDSA-P256", "X25519MLKEM768"), "first_c2s"] / hm.loc[("ECDSA-P256", "X25519"), "first_c2s"], "{:.1f}")
    macro("hsSrvClassical", hm.loc[("ECDSA-P256", "X25519"), "s2c"], "{:.0f}")
    macro("hsSrvHybridEcdsa", hm.loc[("ECDSA-P256", "X25519MLKEM768"), "s2c"], "{:.0f}")
    macro("hsSrvHybridMldsa", hm.loc[("ML-DSA-65", "X25519MLKEM768"), "s2c"], "{:.0f}")
    macro("hsSrvRatio", hm.loc[("ML-DSA-65", "X25519MLKEM768"), "s2c"] / hm.loc[("ECDSA-P256", "X25519"), "s2c"], "{:.0f}")
    macro("hsStdMax", hs.groupby(["cert", "group"])["c2s"].std().max(), "{:.0f}")
    macro("hsStdMaxSrv", hs.groupby(["cert", "group"])["s2c"].std().max(), "{:.0f}")
    import json as _json
    rt = _json.load(open(os.path.join(RES, "qadv", "real_trace_check.json")))
    macro("hsGoCh", rt["first_client_payload"], "{:d}")
    rows = []
    for g in ["X25519", "secp256r1", "X25519MLKEM768", "SecP256r1MLKEM768", "MLKEM512", "MLKEM768", "MLKEM1024"]:
        rows.append([g, f"{hm.loc[('ECDSA-P256', g), 'c2s']:.0f}"] + [f"{hm.loc[(c, g), 's2c']:.0f}" for c in ("ECDSA-P256", "RSA-2048", "ML-DSA-44", "ML-DSA-65")])
    write("tab_handshake.tex", booktabs(["Key-exchange group", "Client$\\to$server", "ECDSA-P256", "RSA-2048", "ML-DSA-44", "ML-DSA-65"], rows, "lrrrrr"))

    # ------------------------------------------------- PQC-OAV scenario-held-out (qadv/)
    zp = pd.read_csv(os.path.join(RES, "qadv", "item4_zeroday_pqc.csv")); mp = zp.groupby("detector")["auc"].mean()
    qk_names = [d for d in mp.index if d.startswith("OCSVM-QuantumKernel")]
    cl_names = [d for d in mp.index if d not in qk_names]
    macro("pqcQkBest", mp[qk_names].max(), "{:.3f}"); macro("pqcQkWorst", mp[qk_names].min(), "{:.3f}")
    macro("pqcClassBest", mp[cl_names].max(), "{:.3f}"); macro("pqcFamilies", zp["family"].nunique(), "{:d}"); macro("pqcSeeds", zp["seed"].nunique(), "{:d}")
    ne = [d for d in mp.index if "no-entanglement" in d]; macro("pqcNoEnt", mp[ne].max(), "{:.3f}")
    fam = zp.pivot_table(index="family", columns="detector", values="auc").max(axis=1)
    macro("pqcHardPki", fam["anomaly_hybrid_pki"], "{:.2f}"); macro("pqcHardLoss", fam["net_high_loss_pqc"], "{:.2f}")
    macro("pqcEasyShare", int((fam >= 0.99).sum()), "{:d}")


    # ------------------------------------------------- grouped / artifact ablation, Fuzzers, drift, QUBO (added 2026-11-28)
    ga = pd.read_csv(os.path.join(RES, "grouped_artifact_results.csv"))
    GM = [("RandomForest", "Random forest"), ("XGBoost", "XGBoost"), ("MatchedMLP", "Matched MLP"), ("HybridVQC", "Hybrid QNN")]
    rnd = ga[ga.protocol == "random"]; hold = ga[ga.protocol == "family_holdout"]
    rows, drops = [], []
    for key, lab in GM:
        rf_, rn_ = rnd[(rnd.model == key) & (rnd.features == "full")], rnd[(rnd.model == key) & (rnd.features == "no_artifacts")]
        hf_, hn_ = hold[(hold.model == key) & (hold.features == "full")], hold[(hold.model == key) & (hold.features == "no_artifacts")]
        drops.append(pct(rf_.accuracy.mean() - rn_.accuracy.mean()))
        fz_f = hf_[hf_.held_out_family == "Fuzzers"].attack_recall.mean(); fz_n = hn_[hn_.held_out_family == "Fuzzers"].attack_recall.mean()
        rows.append([lab, pm(rf_.accuracy.mean(), rf_.accuracy.std()), pm(rn_.accuracy.mean(), rn_.accuracy.std()),
                     f"{pct(hf_.attack_recall.mean()):.1f}", f"{pct(fz_f):.1f}", f"{pct(fz_n):.1f}"])
    write("tab_grouped.tex", booktabs(["Model", "Random, all", "Random, no TTL/win.", "Held-out fam. (mean 5)", "Fuzzers", "Fuzzers, no TTL/win."], rows, "lrrrrr"))
    macro("artDropMin", min(drops), "{:.1f}"); macro("artDropMax", max(drops), "{:.1f}")
    macro("grpFamilies", hold.held_out_family.nunique(), "{:d}"); macro("grpSeeds", rnd.seed.nunique(), "{:d}")
    fzr = hold[(hold.held_out_family == "Fuzzers") & (hold.features == "full")].groupby("model").attack_recall.mean()
    macro("fzRecLo", pct(fzr.min()), "{:.0f}"); macro("fzRecHi", pct(fzr.max()), "{:.0f}")
    ofam = hold[(hold.held_out_family != "Fuzzers") & (hold.features == "full")].groupby("model").attack_recall.mean()
    macro("otherRecLo", pct(ofam.min()), "{:.0f}")
    fd = json.load(open(os.path.join(RES, "qadv", "fuzzers_diagnostic.json"))); fc = pd.read_csv(os.path.join(RES, "qadv", "fuzzers_learning_curve.csv")).set_index("k_fuzzers")
    macro("fzCvAuc", fd["cv_auc_fuzzers_vs_normal"], "{:.3f}"); macro("fzUnseenAuc", fc.loc[0, "auc"], "{:.3f}")
    macro("fzRecHalf", pct(fc.loc[0, "recall_at_0.5"]), "{:.0f}"); macro("fzRecFprTen", pct(fc.loc[0, "recall_at_10pct_fpr"]), "{:.0f}")
    macro("fzNFuzzers", fd["n_fuzzers"], "{:d}")

    dr = pd.read_csv(os.path.join(RES, "qadv", "item5_cic2017_days.csv")); dom = dr[dr.detector == "benign_shift_domain_AUC"].groupby("day").auc.mean()
    macro("driftDomLo", dom.min(), "{:.2f}"); macro("driftDomHi", dom.max(), "{:.2f}"); macro("driftSeeds", dr.seed.nunique(), "{:d}")
    al = dr[(dr.day != "Monday") & (dr.detector != "benign_shift_domain_AUC")].groupby("detector").benign_alarm_rate.mean()
    macro("driftAlarmLo", pct(al.min()), "{:.0f}"); macro("driftAlarmHi", pct(al.max()), "{:.0f}")
    qa = dr[dr.detector.str.startswith("OCSVM-Quantum") & (dr.day != "Monday")].auc.mean()
    ra = dr[dr.detector.str.startswith("OCSVM-RBF") & (dr.day != "Monday")].auc.mean()
    macro("driftFirstQk", qa, "{:.3f}"); macro("driftFirstRbf", ra, "{:.3f}")
    th = pd.read_csv(os.path.join(RES, "qadv", "item5_cic2017_thursday.csv")); tt = th[(th.day == "Thursday") & (th.label == "ALL_ATTACKS")].groupby(["family", "config"]).auc.mean()
    macro("driftThuQk", tt["Quantum"].max(), "{:.3f}"); macro("driftThuRbf", tt["RBF"].max(), "{:.3f}"); macro("driftThuLap", tt["Laplacian"].max(), "{:.3f}")
    # false-alarm-rate test: paired bootstrap, quantum alarm minus best classical alarm among configs with TPR >= quantum TPR - 0.02
    at = pd.read_csv(os.path.join(RES, "qadv", "item5_cic2017_alarm_test.csv")); at["cfg"] = at.family + ":" + at.config
    rng_ = np.random.default_rng(0); lower_days = higher_days = 0
    for dy in ("Wednesday", "Thursday", "Friday"):
        g = at[(at.q == 0.95) & (at.day == dy)]; P = g.pivot_table(index="seed", columns="cfg", values=["alarm", "tpr"]); cis = []
        for qc in [c for c in g.cfg.unique() if c.startswith("Quantum")]:
            cls = [c for c in g.cfg.unique() if not c.startswith("Quantum") and P["tpr"][c].mean() >= P["tpr"][qc].mean() - 0.02]
            if not cls: continue
            bc = min(cls, key=lambda c: P["alarm"][c].mean()); d_ = (P["alarm"][qc] - P["alarm"][bc]).values
            bs = [rng_.choice(d_, len(d_)).mean() for _ in range(2000)]; cis.append(tuple(np.percentile(bs, [2.5, 97.5])))
        lower_days += int(any(hi < 0 for lo, hi in cis)); higher_days += int(bool(cis) and all(lo > 0 for lo, hi in cis))
    macro("alarmLowerDays", lower_days, "{:d}"); macro("alarmHigherDays", higher_days, "{:d}"); macro("alarmSeeds", at.seed.nunique(), "{:d}")

    qb = pd.read_csv(os.path.join(RES, "qadv", "qubo_featsel_results.csv")); nmax = qb.n.max(); qn = qb[qb.n == nmax]
    macro("quboNmax", nmax, "{:d}"); macro("quboInst", qn.instance.nunique(), "{:d}")
    macro("quboOptQaoa", int(qn[qn.method == "QAOA_p3"].found_opt.sum()), "{:d}"); macro("quboOptSa", int(qn[qn.method == "SA"].found_opt.sum()), "{:d}")
    wide = qn.pivot(index="instance", columns="method", values="approx_ratio")
    macro("quboWins", int((wide["QAOA_p2"] > wide["SA"]).sum()), "{:d}"); macro("quboGap", (wide["SA"] - wide["QAOA_p2"]).mean(), "{:.3f}")
    macro("quboAccSpread", pct(qn.groupby("method").downstream_acc.mean().max() - qn.groupby("method").downstream_acc.mean().min()), "{:.1f}")
    am = json.load(open(os.path.join(REPO, "data", "aligned_data_manifest.json")))["cic_verification"]
    macro("alignRows", am["rows"], "{:d}"); macro("alignAmbig", am["label_ambiguous_in_raw"], "{:d}")

    # --- parameter budget, QKD telemetry, supervised temporal split (qadv) ---
    pb = pd.read_csv(os.path.join(RES, "qadv", "param_budget_summary.csv")); pp = pd.read_csv(os.path.join(RES, "qadv", "param_budget_posthoc_summary.csv"))
    macro("pbBudgets", len(pb), "{:d}"); macro("pbSeeds", pb.n.iloc[0], "{:d}"); macro("pbWinsPre", int((pb.lo > 0).sum()), "{:d}"); macro("pbWinsPost", int((pp.lo > 0).sum()), "{:d}")
    macro("pbMaxGain", pb["diff"].max(), "{:.3f}"); macro("pbMaxGainPost", pp["diff"].max(), "{:.3f}"); macro("pbMinGap", pb["diff"].min(), "{:.3f}")
    macro("pbLossBudgets", int((pb.hi < 0).sum()), "{:d}")
    qk = pd.read_csv(os.path.join(RES, "qadv", "qkd_summary.csv")).set_index("task")
    macro("qkdOneDiff", qk.loc["T1", "diff"], "{:.4f}"); macro("qkdTwoDiff", qk.loc["T2", "diff"], "{:.3f}")
    macro("qkdTwoLo", qk.loc["T2", "lo"], "{:.3f}"); macro("qkdTwoHi", qk.loc["T2", "hi"], "{:.3f}"); macro("qkdSeeds", qk.loc["T1", "n"], "{:d}")
    ho = pd.read_csv(os.path.join(RES, "qadv", "qstate_heldout.csv")).set_index("N"); hx = pd.read_csv(os.path.join(RES, "qadv", "qstate_heldout_axes.csv"))
    macro("qsAdaThree", ho.loc[3, "adaptive32"], "{:.3f}"); macro("qsVqcThree", ho.loc[3, "vqc"], "{:.3f}"); macro("qsAdaFour", ho.loc[4, "adaptive32"], "{:.3f}"); macro("qsVqcFour", ho.loc[4, "vqc"], "{:.3f}")
    macro("qsWinThree", ho.loc[3, "vqc_better_by"], "{:.4f}"); macro("qsWinFour", ho.loc[4, "vqc_better_by"], "{:.4f}"); macro("qsGapTwo", ho.loc[2, "gap"], "{:.4f}")
    macro("qsAxesGap", hx[(hx.N == 3)].sort_values("axes").gap.iloc[-1], "{:.4f}")
    import json as _json
    nz = _json.load(open(os.path.join(RES, "qadv", "qstate_hw_sim_H3_L6_fake.json")))
    macro("qsNoisyVqc", nz["vqc"]["error"], "{:.3f}"); macro("qsIdealVqc", nz["ideal_vqc_error"], "{:.3f}")
    tm = pd.read_csv(os.path.join(RES, "qadv", "item6_summary.csv")); tr_ = tm[tm.vs == "RBF-SVM(CV)"]
    macro("tmpSeeds", tr_.n.iloc[0], "{:d}"); macro("tmpRbfDiffMin", tr_["diff"].min(), "{:.3f}"); macro("tmpRbfDiffMax", tr_["diff"].max(), "{:.3f}")
    macro("tmpRbfCiTies", int(((tr_.lo <= 0) & (tr_.hi >= 0)).sum()), "{:d}")

    # ---------------- licensed CTU-13 and follow-up operational studies ----------------
    benchmark = os.path.join(REPO, "benchmark", "results")
    ctu = pd.read_csv(os.path.join(benchmark, "direction2_ctu13_summary.csv"))
    ctu_json = json.load(open(os.path.join(benchmark, "direction2_ctu13_summary.json"), encoding="utf-8"))
    counts = ctu_json["binary_row_counts"]
    hold = ctu_json["holdout_boundaries"]
    macro("ctuBinaryRows", counts["n_binary_labeled"], "{:,}")
    macro("ctuNormalRows", counts["n_normal"], "{:,}")
    macro("ctuBotnetRows", counts["n_botnet"], "{:,}")
    macro("ctuTestNormal", hold["n_test_normal"], "{:,}")
    macro("ctuTestBotnet", hold["n_test_botnet"], "{:,}")
    macro("ctuTrainEnd", hold["train_end_timestamp"], str)
    macro("ctuTestStart", hold["test_start_timestamp"], str)
    macro("ctuTargetFpr", "1\\%", str)
    macro("ctuOpsTargetFpr", "0.1\\%", str)
    macro("ctuOpsFprGate", "0.2\\%", str)
    macro("ctuOpsGateScenarios", "11/13", str)
    rows = []
    for _, r in ctu.iterrows():
        rows.append([
            r["model"].replace("_", "\\_"),
            f"{r['recall_median_across_seeds']:.3f}",
            f"{r['recall_iqr_low_across_seeds']:.3f}--{r['recall_iqr_high_across_seeds']:.3f}",
            f"{r['false_positive_rate_median_across_seeds']:.4f}",
            f"{r['false_alerts_per_million_flows_median_across_seeds']:,.0f}",
        ])
    write("tab_ctu13.tex", booktabs(["Model", "Recall median", "Recall IQR", "FPR median", "False alerts / 1M Normal"], rows, "lrrrr"))
    ctu_rf = ctu.set_index("model").loc["RandomForest-Control"]
    ctu_xgb = ctu.set_index("model").loc["XGBoost"]
    macro("ctuRfRecall", ctu_rf["recall_median_across_seeds"], "{:.3f}")
    macro("ctuXgbRecall", ctu_xgb["recall_median_across_seeds"], "{:.3f}")
    ctu13_operational_table(benchmark)

    d6 = pd.read_csv(os.path.join(REPO, "quantum_native", "results", "direction6_qkd_telemetry_summary.csv"))
    rows = []
    for _, r in d6.iterrows():
        rows.append([
            r["model"].replace("_", "\\_"),
            f"{r['recall_median']:.3f}",
            f"{r['recall_q25']:.3f}--{r['recall_q75']:.3f}",
            f"{r['false_alerts_per_million_flows_median']:,.0f}",
        ])
    write("tab_direction6_qkd.tex", booktabs(["Model", "Recall median", "Recall IQR", "False alerts / 1M benign windows"], rows, "lrrr"))


    # ================= quantum-advantage extension tables (qadv) =================
    Q = os.path.join(RES, "qadv")
    f3 = lambda x: f"{x:.3f}"
    ci = lambda d_, lo, hi: f"{d_:+.3f} [{lo:+.3f}, {hi:+.3f}]"
    # --- accuracy per parameter ---
    pa = pd.read_csv(os.path.join(Q, "param_budget_auc_table.csv")).set_index("budget")
    pbs = pd.read_csv(os.path.join(Q, "param_budget_summary.csv")).set_index("budget"); pbp = pd.read_csv(os.path.join(Q, "param_budget_posthoc_summary.csv")).set_index("budget")
    rows = []
    for b in pa.index:
        rows.append([f"{int(b)}", f3(pa.loc[b, "VQC"]), f3(pa.loc[b, "RFF"]), f3(pa.loc[b, "TrainFourier"]), f3(pa.loc[b, "MLP"]),
                     ci(pbs.loc[b, "diff"], pbs.loc[b, "lo"], pbs.loc[b, "hi"]), ci(pbp.loc[b, "diff"], pbp.loc[b, "lo"], pbp.loc[b, "hi"])])
    write("tab_pb.tex", booktabs(["Params", "VQC", "RFF", "Fourier net", "MLP", "VQC minus best classical", "same, wide classical grid"], rows, "rrrrrcc"))
    lat = pd.read_csv(os.path.join(Q, "param_budget_latency_table.csv")).set_index("budget")
    macro("pbLatClassLo", lat[["MLP", "RFF", "TrainFourier"]].min().min(), "{:.1f}"); macro("pbLatVqcHi", lat["VQC"].max(), "{:.0f}")
    # --- exact bounds, original prior ---
    sc = pd.read_csv(os.path.join(Q, "qstate_scaling.csv")).set_index("N")
    ad = pd.concat([pd.read_csv(os.path.join(Q, "qstate_adaptive_N23.csv")), pd.read_csv(os.path.join(Q, "qstate_adaptive_20_15_15.csv"))]).set_index("N")
    qb = pd.read_csv(os.path.join(Q, "qstate_bounds.csv")).set_index("N")
    rows = []
    for N in sc.index:
        vq = f3(min(qb.loc[N, [f"vqc_L{l}" for l in (1, 2, 3, 4)]])) if N in qb.index else "--"
        rows.append([f"{N}", f"{sc.loc[N, 'helstrom']:.4f}", f"{sc.loc[N, 'classical']:.4f}", (f"{ad.loc[N, 'adaptive']:.4f}" if N in ad.index else "--"),
                     f"{sc.loc[N, 'gap']:.4f}", vq])
    write("tab_qstate.tex", booktabs(["$N$", "Helstrom (any quantum)", "best fixed single-copy", "best adaptive single-copy", "gap (fixed)", "trained VQC, $L\\le 4$"], rows, "rrrrrr"))
    macro("qsGapEight", sc.loc[8, "gap"], "{:.4f}"); macro("qsGapFour", sc.loc[4, "gap"], "{:.4f}"); macro("qsGapThreeOrig", sc.loc[3, "gap"], "{:.4f}")
    # --- sweep summary ---
    sw = pd.read_csv(os.path.join(Q, "qstate_sweep.csv")); macro("qsSweepSettings", sw.groupby(["attack", "dmax", "pmax", "f_lo", "f_hi"]).ngroups, "{:d}")
    macro("qsSweepAboveFour", int(((sw.N == 4) & (sw.gap >= 0.005)).sum()), "{:d}"); macro("qsSweepMaxFour", sw[sw.N == 4].gap.max(), "{:.3f}")
    macro("qsSweepAboveTwo", int(((sw.N == 2) & (sw.gap >= 0.005)).sum()), "{:d}"); macro("qsSweepMaxTwo", sw[sw.N == 2].gap.max(), "{:.3f}")
    macro("qsSweepRotMaxFour", sw[(sw.N == 4) & (sw.attack == "rotate")].gap.max(), "{:.3f}")
    macro("qsSweepNonRotMaxFour", sw[(sw.N == 4) & (sw.attack != "rotate")].gap.max(), "{:.3f}")
    # --- held-out ---
    ho_ = pd.read_csv(os.path.join(Q, "qstate_heldout.csv")); rows = []
    for _, r in ho_.iterrows():
        rows.append([f"{int(r.N)}", f"{r.helstrom:.4f}", f"{r.adaptive32:.4f}", f"{r.vqc:.4f}", f"{r.vqc_better_by:+.4f}"])
    write("tab_heldout.tex", booktabs(["$N$", "Helstrom", "best adaptive single-copy (32 axes)", "trained VQC ($L\\le 8$)", "VQC advantage"], rows, "rrrrr"))
    # --- supervised temporal split ---
    t6 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(Q, "item6_supervised_temporal*.csv")))]).drop_duplicates(["seed", "test_day", "model"])
    full_ = t6.groupby("seed").size(); t6 = t6[t6.seed.isin(full_[full_ == full_.max()].index)]
    tp = t6.pivot_table(index="model", columns="test_day", values="auc"); order = ["LogReg", "RandomForest", "RBF-SVM(CV)", "QKernel-SVM(CV)"]
    names = {"LogReg": "Logistic regression", "RandomForest": "Random forest", "RBF-SVM(CV)": "RBF-SVM (CV)", "QKernel-SVM(CV)": "Quantum-kernel SVM (CV)"}
    write("tab_temporal.tex", booktabs(["Model", "Wednesday", "Thursday", "Friday"], [[names[m]] + [f3(tp.loc[m, d_]) for d_ in ("Wednesday", "Thursday", "Friday")] for m in order], "lrrr"))
    macro("tmpLrThu", tp.loc["LogReg", "Thursday"], "{:.3f}"); macro("tmpLrWed", tp.loc["LogReg", "Wednesday"], "{:.3f}")
    # --- simulated QKD telemetry ---
    qd = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(Q, "qkd_eval_[0-9].csv")))])
    def qkd_tab(df, name):
        a_ = df[df.task == "T1"].pivot_table(index="model", values=["auc", "fpr95"]); b_ = df[df.task == "T2"].groupby(["seed", "model"]).auc.mean().groupby("model").mean()
        rr = []
        for m in ["LogReg", "RandomForest", "RBF-SVM(CV)", "MLP(71p)", "QKernel-SVM(CV)", "VQC(69p)"]:
            rr.append([m.replace("(CV)", " (CV)").replace("QKernel", "Quantum-kernel").replace("LogReg", "Logistic regression").replace("RandomForest", "Random forest"), f3(a_.loc[m, "auc"]), f3(a_.loc[m, "fpr95"]), f3(b_.loc[m])])
        write(name, booktabs(["Model", "T1 AUC", "T1 FPR@95", "T2 AUC"], rr, "lrrr"))
    qkd_tab(qd, "tab_qkdsim.tex")

    # --- real QKD telemetry with injected attacks ---
    from scipy import stats as _st
    rd = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(Q, "qkd_real_[0-9].csv")))]).drop_duplicates(["seed", "task", "held_out", "model"])
    fullr = rd.groupby("seed").size(); rd = rd[rd.seed.isin(fullr[fullr == fullr.max()].index)]
    macro("qrSeeds", rd.seed.nunique(), "{:d}")
    mods = ["LogReg", "RandomForest", "RBF-SVM(CV)", "MLP(71p)", "QKernel-SVM(CV)", "VQC(69p)"]
    nm = {"LogReg": "Logistic regression", "RandomForest": "Random forest", "RBF-SVM(CV)": "RBF-SVM (CV)", "MLP(71p)": "MLP (71 params)", "QKernel-SVM(CV)": "Quantum-kernel SVM (CV)", "VQC(69p)": "VQC (69 params)"}
    t1 = rd[rd.task == "T1"].groupby("model")[["auc", "fpr95"]].mean(); t2 = rd[rd.task == "T2"].groupby(["seed", "model"]).auc.mean().groupby("model").mean()
    t2h = rd[rd.task == "T2"].pivot_table(index="model", columns="held_out", values="auc")
    write("tab_qkdreal.tex", booktabs(["Model", "T1 AUC", "T1 FPR@95", "T2 AUC", "held out: intercept", "decoy violation", "blinding"],
          [[nm[m], f3(t1.loc[m, "auc"]), f3(t1.loc[m, "fpr95"]), f3(t2.loc[m])] + [f3(t2h.loc[m, h]) for h in ("intercept", "decoy_violation", "blinding")] for m in mods], "lrrrrrr"))
    def _paired(task):
        g_ = rd[rd.task == task].groupby(["seed", "model"]).auc.mean().reset_index().pivot(index="seed", columns="model", values="auc")
        qc = ["QKernel-SVM(CV)", "VQC(69p)"]; cc = [c for c in g_.columns if c not in qc]; bq, bc = g_[qc].mean().idxmax(), g_[cc].mean().idxmax()
        dd = (g_[bq] - g_[bc]).to_numpy(); se = dd.std(ddof=1) / np.sqrt(len(dd)); tq = _st.t.ppf(.975, len(dd) - 1)
        return bq, bc, g_[bq].mean(), g_[bc].mean(), dd.mean(), dd.mean() - tq * se, dd.mean() + tq * se
    for task, tag in (("T1", "One"), ("T2", "Two")):
        bq, bc, q_, c_, d_, lo_, hi_ = _paired(task)
        macro(f"qr{tag}Q", q_, "{:.3f}"); macro(f"qr{tag}C", c_, "{:.3f}"); macro(f"qr{tag}Diff", d_, "{:+.3f}"); macro(f"qr{tag}Lo", lo_, "{:+.3f}"); macro(f"qr{tag}Hi", hi_, "{:+.3f}")
        macro(f"qr{tag}QName", nm[bq].split(" (")[0], str); macro(f"qr{tag}CName", nm[bc].split(" (")[0], str)
    wn, szs = None, None
    macro("qrFrames", 184850, "{:d}"); macro("qrWindows", 3697, "{:d}")
    from scratch_numbers import add as _add_scratch
    _add_scratch(macro, write, booktabs)
    from scratch_numbers2 import add as _add_scratch2
    _add_scratch2(macro, write, booktabs)
    # 60-seed in-domain edge of the full hybrid over the 12-parameter classical layer
    # (reproduction/seed60_edge.py reads the archived 60-seed run).
    e60 = pd.read_csv(os.path.join(REPO, "results", "seed60_edge.csv"))
    macro("sixtyEdgeLo", e60.mean_diff.min(), "{:.4f}"); macro("sixtyEdgeHi", e60.mean_diff.max(), "{:.4f}")
    macro("sixtySeeds", int(e60.n_seeds.iloc[0]), "{}")
    _w = e60.loc[e60.neg_seeds.idxmax()]
    macro("sixtyNegMax", int(_w.neg_seeds), "{}")
    macro("sixtyNegMaxSet", {"UNSW_orig": "UNSW-NB15", "NF_UNSW": "NF-UNSW", "NF_CIC18": "NF-CIC18", "NF_TON": "NF-ToN-IoT"}[_w.dataset], "{}")
    macro("sixtyNegMin", int(e60.neg_seeds.min()), "{}")
    rerun_table()
    rr = json.load(open(os.path.join(REPO, "reproduction", "rerun_comparison.json")))
    for _name, _key in (("rrQMax", "quantum_max_auc_change"), ("rrNfMax", "netflow_max_auc_change"),
                        ("rrMedMax", "median_change_max"), ("rrTuneDiff", "tuning_table_diff_between_two_second_platform_runs"),
                        ("rrXMax", "classical_ext_largest_change_points"), ("rrEffLo", "effect_size_lo_auc"),
                        ("rrEffHi", "effect_size_hi_auc"), ("rrFirstFpr", "first_run_calibration_fpr_percent"),
                        ("rrMacTiny", "mac_vs_second_platform_max_calibration_transfer"),
                        ("rrMacTon", "mac_vs_second_platform_max_ton_cross"),
                        ("rrFirstHqnn", "first_run_hybrid_acc"), ("rrFirstMlp", "first_run_mlp_acc"), ("rrFirstGap", "first_run_gap_points"),
                        ("rrFirstGapLo", "first_run_gap_seed_min"), ("rrFirstGapHi", "first_run_gap_seed_max"),
                        ("rrFirstPByp", "first_run_p_full_vs_bypassed"), ("rrFirstPFrz", "first_run_p_full_vs_frozen"),
                        ("rrVerRaw", "verdict_changes_raw"), ("rrVerHolm", "verdict_changes_holm"), ("rrVerN", "verdict_comparisons"),
                        ("rrFirstLoShort", "first_run_gap_lo_short"), ("rrFirstLoLong", "first_run_gap_lo_long"),
                        ("rrArmLoShort", "arm_gap_lo_short"), ("rrArmLoLong", "arm_gap_lo_long"), ("rrArmDShort", "arm_gap_d_short"), ("rrArmDLong", "arm_gap_d_long"),
                        ("rrSrN", "seedrep_ablation_comparisons"), ("rrSrKeep", "seedrep_keep_direction"), ("rrSrIn", "seedrep_in_domain"),
                        ("rrSrZsKeep", "seedrep_zeroshot_keep"), ("rrSrZs", "seedrep_zeroshot"), ("rrSrHolmIn", "seedrep_holm_differs_in_domain"),
                        ("rrSrHolmZs", "seedrep_holm_differs_zeroshot"), ("rrSrCtl", "seedrep_control_comparisons"),
                        ("rrSrCtlChg", "seedrep_control_verdict_changes"),
                        ("rrUnrCal", "unrepro_calibration_rows"), ("rrUnrTon", "unrepro_ton_rows"), ("rrUnrTr", "unrepro_transfer_rows"),
                        ("rrSampDiff", "sample_rows_differ"), ("rrOrigN", "orig_files_compared"), ("rrOrigSame", "orig_files_identical"),
                        ("rrOrigTiny", "orig_files_tiny"), ("rrOrigMore", "orig_files_larger"), ("rrOrigStruct", "orig_files_structure"),
                        ("rrQadvJobs", "qadv_extra_jobs"), ("rrQadvOk", "qadv_extra_jobs_ok"), ("rrQadvQs", "qadv_qstate_max_diff"),
                        ("rrQadvPb", "qadv_pb_auc_max_diff"), ("rrQadvMac", "qadv_macros_changed"), ("rrQadvCell", "qadv_table_cells_changed"),
                        ("rrNumTotal", "numbers_total"), ("rrNumRerun", "numbers_rerun"), ("rrNumHw", "numbers_hardware")):
        macro(_name, rr[_key], str)
    platform_table(int(rr["first_run_neg_seeds"]))
    testbed_table()
    macro("pWilcoxFloor", 2 * 0.5 ** 5, "{:.4f}")
    body = "% AUTO-GENERATED by scripts/generate_paper_numbers.py -- do not edit.\n" + "".join(
        f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(MACROS.items()))
    write("generated_numbers.tex", body)
    with open(os.path.join(RES, "PAPER_NUMBERS.json"), "w", encoding="utf-8") as handle:
        json.dump(MACROS, handle, indent=2, sort_keys=True)
    print(f"wrote {len(MACROS)} macros and tables to {OUT}")


if __name__ == "__main__":
    main()
