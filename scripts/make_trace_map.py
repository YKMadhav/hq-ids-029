#!/usr/bin/env python3
"""Write paper/TRACE_MAP.md: for each table and figure, the result files, the script and the command.

The rows below are kept by hand. The script checks that every path exists, that every table and figure
in paper.tex has a row, and works out which one-command runner calls each script."""
import glob, os, re, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO)
C = "classical/"; Q = "results/qadv/"; QR = "quantum/results/"; BR = "benchmark/results/"
# section: [(label, result files (globs), scripts, command or note)]
ROWS = {
 "Original study (UNSW-NB15)": [
  ("tab:platforms", ["reproduction/replication_runs/*.zip", "reproduction/replication_runs/first_run_generated_numbers.tex"], [], "Read from archived runs on four machines; not recomputed"),
  ("tab:primary", ["results/official_heldout_*_official_30k.*"], ["scripts/run_official_heldout_eval.py"], "--train-source official --max-train 30000 --tag _official_30k"),
  ("tab:full", ["results/official_heldout_*_official_full.*"], ["scripts/run_official_heldout_eval.py"], "see reproduce.sh step 13"),
  ("tab:abl", ["results/official_heldout_results_official_30k_ablation.csv"], ["scripts/run_official_heldout_eval.py"], "see reproduce.sh step 13"),
  ("tab:s30", ["results/stress_30seeds.csv"], ["experiments/run_stress_tests.py"], ""),
  ("fig:abl", ["results/official_heldout_results_official_30k_ablation.csv", "results/stress_30seeds.csv"], ["scripts/make_paper_figures.py"], "python3 scripts/make_paper_figures.py"),
  ("tab:p4", ["results/phase4_setup_header_results.csv"], ["scripts/run_phase4_earlypacket_benchmark.py"], ""),
  ("tab:zd", ["results/zeroday_results.csv"], ["scripts/run_zeroday_benchmark.py"], ""),
  ("tab:mc", ["results/multiclass_summary.json"], ["scripts/run_multiclass_benchmark.py"], ""),
  ("tab:grp", ["results/grouped_artifact_results.csv"], ["scripts/run_grouped_artifact_ablation.py"], "python3 scripts/run_grouped_artifact_ablation.py"),
 ],
 "Advantage search": [
  ("tab:qzd", [Q + "item4_zeroday.csv", Q + "item4_zeroday_cic.csv"], ["qadv/item4_zeroday.py"], "10 unsw (and: 10 cic, which needs the private CIC-IDS2017 sample)"),
  ("tab:qfs", [Q + "item3_fewshot.csv"], ["qadv/item3_fewshot.py"], "6"),
  ("fig:fewshot", [Q + "item3_fewshot.csv"], ["scripts/make_paper_figures.py"], "python3 scripts/make_paper_figures.py"),
  ("tab:pb", [Q + "param_budget_*.csv"], ["qadv/param_budget.py", "qadv/param_budget_tuned.py", "qadv/analyze_param_budget.py"], "reproduction/run_qadv_extra.py --group pb"),
  ("tab:tmp", [Q + "item6_supervised_temporal*.csv", Q + "item6_summary.csv"], ["qadv/item6_cic2017_supervised_temporal.py", "qadv/analyze_item6.py"], "SAMPLE_CSV SEEDS OUT_CSV; the CIC-IDS2017 sample is private"),
  ("tab:qkdreal", [Q + "qkd_real_*.csv"], ["qadv/qkd_real.py"], "python -m qadv.qkd_real DATA_CSV SEEDS OUT_CSV; DATA_CSV is external (rmnigm/qber-forecasting)"),
  ("tab:qstate", [Q + "qstate_scaling.csv", Q + "qstate_bounds.csv", Q + "qstate_adaptive_*.csv"], ["qadv/qstate/scaling.py", "qadv/qstate/bounds.py", "qadv/qstate/adaptive.py"], "adaptive: 2,3 20,15,15 and 4,5 20,15,15; the N23 file name was changed by hand"),
  ("tab:heldout", [Q + "qstate_heldout.csv"], ["qadv/qstate/heldout.py"], "reproduction/run_qadv_extra.py --group a"),
  ("fig:heldout", [Q + "qstate_heldout.csv"], ["scripts/make_paper_figures.py"], "python3 scripts/make_paper_figures.py"),
  ("tab:hs", [Q + "handshake_sizes.csv", Q + "real_trace_check.json"], ["qadv/handshake_sizes.py", "qadv/check_real_trace.py"], "handshake_sizes needs OpenSSL 3.5; timings and sizes are machine measurements"),
 ],
 "Extended classical study": [
  ("tab:xtune", [C + "tuning/tuned_vs_default.csv"], ["classical/tune.py"], ""),
  ("tab:xseeds", [C + "directions/seeds.csv"], ["classical/directions.py"], "mode seeds"),
  ("tab:xextra", [C + "directions/extra.csv"], ["classical/directions.py"], "mode extra"),
  ("tab:xunsup", [C + "directions/unsup.csv"], ["classical/directions.py"], "mode unsup"),
  ("tab:xthresh", [C + "directions/thresh.csv"], ["classical/directions.py"], "mode thresh"),
  ("tab:xartifact", [C + "directions/artifact.csv"], ["classical/directions.py"], "mode artifact"),
  ("tab:xton", [C + "ton/ton_audit.json", C + "ton/ton_cross_all.csv"], ["classical/ton_cross.py"], "ton_cross_all.csv is not fully reproducible (see paper)"),
  ("tab:xcross", [C + "ton/ton_cross_all.csv"], ["classical/ton_cross.py"], "not fully reproducible (see paper)"),
  ("tab:xtransfer", [C + "transfer/transfer_fix_all.csv"], ["classical/transfer_fix.py"], "not fully reproducible (see paper)"),
  ("tab:xcalib", [C + "calib/calibration_summary.csv"], ["classical/calib_group.py"], ""),
  ("tab:xgroup", [C + "calib/group_splits.csv"], ["classical/calib_group.py"], ""),
  ("tab:xactive", [C + "netflow_dir/active_labelling.csv"], ["classical/netflow_directions.py"], ""),
  ("tab:xevasion", [C + "netflow_dir/evasion.csv"], ["classical/netflow_directions.py"], ""),
 ],
 "NetFlow v3 benchmark and hardware": [
  ("tab:scdedup", ["data/netflow_v3_reports/*.json"], ["data_prep/make_v3_samples.py"], "run through datasets/prepare.py or alone; needs the raw UQ files; check with data_prep/check_v3_reports.py"),
  ("tab:scloso", [BR + "v3_invariant.csv"], ["benchmark/run_invariant3.py"], ""),
  ("tab:scgap", [BR + "v3_gap.csv"], ["benchmark/run_gap3.py"], "99 10"),
  ("tab:schw", ["quantum/hw_package/results/*_200pc.json"], ["quantum/hw_package/run_ibm.py", "quantum/hw_package/analyze.py"], "ideal/noisy rerunnable; hardware file is the one IBM run"),
 ],
 "Quantum evaluation on the rebuilt pipeline": [
  ("tab:qabl", [QR + "ablation_stats.csv"], ["quantum/run_ablation.py", "quantum/stats_ablation.py"], ""),
  ("tab:qzs", [QR + "ablation_30seeds.csv"], ["quantum/run_ablation.py"], ""),
  ("tab:qctrl", [QR + "control_stats.csv"], ["quantum/run_control.py", "quantum/stats_generic.py"], ""),
  ("tab:qkern", [QR + "kernel_stats.csv"], ["quantum/run_kernel.py", "quantum/stats_generic.py"], ""),
  ("tab:qsweep", [QR + "sweep_stats.csv"], ["quantum/run_sweep.py", "quantum/stats_generic.py"], ""),
  ("tab:qnoise", [QR + "noise.csv"], ["quantum/run_noise.py"], ""),
  ("tab:qfew", [QR + "fewlabel_stats.csv"], ["quantum/run_fewlabel.py", "quantum/stats_generic.py"], ""),
  ("tab:qnov", [QR + "novel_stats.csv", QR + "novel_family.csv"], ["quantum/run_novel.py", "quantum/stats_novel.py"], "recomputed after the independent reruns"),
  ("fig:novel", [QR + "novel_family.csv"], ["scripts/make_paper_figures.py"], "python3 scripts/make_paper_figures.py"),
  ("tab:testbed", [QR + "testbed_prauc_5seeds.csv"], ["quantum/run_testbed_prauc.py"], "cd quantum && python3 -I run_testbed_prauc.py results/testbed_prauc_5seeds.csv"),
 ],
 "Later studies": [
  ("tab:ctu13", [BR + "direction2_ctu13_summary.*"], ["benchmark/ctu13_benchmark.py"], "raw CTU-13 capture needed"),
  ("tab:ctu13operational", [BR + "ctu13_13_scenarios_*_summary.csv", BR + "ctu13_13_scenarios_*_detailed.csv"], ["benchmark/ctu13_multi_scenario_benchmark.py"], "python3 -m benchmark.ctu13_multi_scenario_benchmark --protocol future_time | leave_family | leave_scenario; raw CTU-13 needed"),
  ("tab:d6qkd", ["quantum_native/results/direction6_qkd_telemetry_summary.csv"], ["quantum_native/qkd_telemetry_benchmark.py"], ""),
  ("tab:multi", ["uc029/kaggle_corrected/run_artifacts/results.csv"], ["uc029/kaggle_corrected/uc029_all_datasets_corrected.ipynb", "scripts/generate_uc029_tables.py"], "notebook run on Kaggle; tables by python3 scripts/generate_uc029_tables.py"),
 ],
 "Reproducibility": [
  ("tab:repro", ["reproduction/replication_runs/rerun_table_*.tex", "reproduction/rerun_comparison.json"], ["scripts/generate_paper_numbers.py"], "counts computed; other figures in the JSON were typed by hand"),
 ],
}


def calls():
    out = {}
    sh = " ".join(l for l in open("reproduce.sh") if "$PYTHON" in l)
    ra = open("reproduction/run_all.py").read(); ra = ra[ra.index("STAGES = ["):ra.index("def main")]
    ex = open("reproduction/run_qadv_extra.py").read(); ex = ex[ex.index('"""', 3) + 3:]
    return {"reproduce.sh": sh, "run_all.py": ra, "run_qadv_extra.py": ex}


def main():
    paper = open("paper/paper.tex").read()
    labels = set(re.findall(r"\\label\{((?:tab|fig):[^}]*)\}", paper))
    have = [r[0] for rows in ROWS.values() for r in rows]
    missing, extra = labels - set(have), set(have) - labels
    assert not missing and not extra and len(have) == len(set(have)), (missing, extra)
    runners = calls()
    out = ["# Trace map: from each paper result to its files", "",
           "Generated by `python3 scripts/make_trace_map.py`. The rows are maintained by hand; the script checks that the",
           "paths exist, that every table and figure has a row, and which runner names the script. A runner naming a",
           "script does not prove it repeats the exact arguments used for the committed file.", "",
           "All tables are written by `scripts/generate_paper_numbers.py` (with `scratch_numbers*.py`), except",
           "`tab:multi` (`generate_uc029_tables.py`). Figures come from `make_paper_figures.py`.", "",
           "**Runner** `none` means you have to run the script yourself.", ""]
    gaps = []
    for section, rows in ROWS.items():
        out += [f"## {section}", "", "| Paper | Result files | Script | Runner | Command or note |", "|---|---|---|---|---|"]
        for label, files, scripts, note in rows:
            for f in files + scripts:
                assert glob.glob(f), f"{label}: no file matches {f}"
            compute = [s for s in scripts if s.endswith(".py") and not s.startswith("scripts/generate") and "make_paper" not in s]
            found, without = [], []
            for s in compute:
                b = os.path.basename(s)
                hit = [n for n, t in runners.items() if re.search(r"(?<![\w])" + re.escape(b), t)]
                if not hit:
                    without.append(b)
                found += [n for n in hit if n not in found]
            run = ", ".join(found) if found else ("none" if compute or "notebook" in note else "-")
            if "NOT ESTABLISHED" in note:
                run = "none"
            if without and found:
                run += "; none for " + ", ".join(without)
            if run.startswith("none") or "none for" in run:
                gaps.append(label)
            cell = lambda xs: "<br>".join(f"`{x}`" for x in xs) or "-"
            out.append(f"| `{label}` | {cell(files)} | {cell(scripts)} | {run} | {note.replace('|', chr(92) + '|')} |")
        out.append("")
    out += ["## What this map cannot tell you", "",
            f"- {len(have)} tables and figures are listed; {len(gaps)} are not fully covered by a one-command runner: " + ", ".join(f"`{g}`" for g in gaps) + ".",
            "- Numbers written only in the running text are not listed here; find the macro name in `paper/paper.tex`",
            "  and search for it in `scripts/`.",
            "- `data/netflow_v3_reports/*.json` has no generating script in the repository.",
            "- The CTU-13, CIC-IDS2017, QKD and NetFlow results need raw or private data that is not in the repository.", ""]
    open("paper/TRACE_MAP.md", "w").write("\n".join(out))
    print(len(have), "rows;", len(gaps), "without runner:", gaps)


if __name__ == "__main__":
    main()
