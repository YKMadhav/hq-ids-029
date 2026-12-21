"""Rerun the qadv scripts that reproduce.sh Step 15 does not run, and that need only the 15 input files.
Usage: PYTHONPATH=. python reproduction/run_qadv_extra.py [--quick] [--fresh] [--group a|pb|qs|all]
Each script gets its own log in results/qadv/extra_logs/. A failure is recorded, and the run continues.
NOT rerun here (reason): item4 pqc, item5_*, item6 (need CIC-PQC_OAV / time-ordered CIC-IDS files that are not
inputs); qkd_* (need real QKD telemetry CSV); qstate/hw_run (needs IBM hardware); handshake_sizes (needs OpenSSL>=3.5);
qstate/adaptive and qstate/export_* (outputs not matched to a command).
Groups: --group a (default, 7 jobs) | pb (param_budget, 40 epochs: seed 0 reproduced the committed file to 0.0) | qs (qstate
sweep/scaling/bounds/confirm/final_checks; arguments read off the committed CSVs, runtimes unknown) | all."""
import json, os, subprocess, sys, time
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JOBS = [  # (name, command, timeout seconds)
    ("check_real_trace", ["qadv/check_real_trace.py"], 300),
    ("fuzzers_diagnostic", ["qadv/fuzzers_diagnostic.py"], 3600),
    ("item1_scale12", ["qadv/item1_scale12.py"], 7200),
    ("item2_mps_tuning", ["qadv/item2_mps_tuning.py", "3"], 7200),
    ("qubo_featsel", ["qadv/qubo_featsel.py"], 14400),
    ("qstate_heldout", ["qadv/qstate/heldout.py"], 14400),
    ("qstate_heldout_axes", ["qadv/qstate/heldout_axes.py"], 14400),
]
PB = [("param_budget_0", ["qadv/param_budget.py", "0,1,2,5,6,7", "40", "results/qadv/param_budget_0.csv"], 21600),
      ("param_budget_3", ["qadv/param_budget.py", "3,4,8,9", "40", "results/qadv/param_budget_3.csv"], 21600),
      ("param_budget_tuned", ["qadv/param_budget_tuned.py", "0,1,2,3,4,5,6,7,8,9", "results/qadv/param_budget_tuned.csv"], 21600),
      ("analyze_param_budget", ["qadv/analyze_param_budget.py"], 600)]
QS = [("qstate_sweep", ["qadv/qstate/sweep.py", "depol,dephase,rotate", "results/qadv/qstate_sweep.csv"], 21600),
      ("qstate_scaling", ["qadv/qstate/scaling.py", "2,3,4,5,6,7,8"], 21600),
      ("qstate_bounds", ["qadv/qstate/bounds.py", "1", "results/qadv/qstate_bounds.csv"], 14400),
      ("qstate_bounds_G2", ["qadv/qstate/bounds.py", "2", "results/qadv/qstate_bounds_G2.csv"], 14400),
      ("qstate_confirm", ["qadv/qstate/confirm.py"], 14400),
      ("qstate_confirm_axes", ["qadv/qstate/confirm_axes.py"], 14400),
      ("qstate_final1", ["qadv/qstate/final_checks.py", "1"], 14400),
      ("qstate_final2", ["qadv/qstate/final_checks.py", "2"], 21600),
      ("qstate_final3", ["qadv/qstate/final_checks.py", "3"], 14400)]
g = sys.argv[sys.argv.index("--group") + 1] if "--group" in sys.argv else "a"
JOBS = {"a": JOBS, "pb": PB, "qs": QS, "all": JOBS + PB + QS}[g]
A = "results/qadv/"
OUTS = {"check_real_trace": ["real_trace_check.json"], "fuzzers_diagnostic": ["fuzzers_diagnostic.json", "fuzzers_learning_curve.csv"],
        "item1_scale12": ["item1_scale12.csv"], "item2_mps_tuning": ["item2_mps_tuning.csv"], "qubo_featsel": ["qubo_featsel_results.csv"],
        "qstate_heldout": ["qstate_heldout.csv"], "qstate_heldout_axes": ["qstate_heldout_axes.csv"],
        "param_budget_0": ["param_budget_0.csv"], "param_budget_3": ["param_budget_3.csv"], "param_budget_tuned": ["param_budget_tuned.csv"],
        "analyze_param_budget": ["param_budget_summary.csv", "param_budget_auc_table.csv", "param_budget_latency_table.csv", "param_budget_posthoc_summary.csv"],
        "qstate_sweep": ["qstate_sweep.csv"], "qstate_scaling": ["qstate_scaling.csv"], "qstate_bounds": ["qstate_bounds.csv"],
        "qstate_bounds_G2": ["qstate_bounds_G2.csv"], "qstate_confirm": ["qstate_confirm.csv"], "qstate_confirm_axes": ["qstate_confirm_axes.csv"],
        "qstate_final1": ["qstate_final1.csv"], "qstate_final2": ["qstate_final2.csv"], "qstate_final3": ["qstate_final3.csv"]}
# qubo_featsel and param_budget resume from an existing output file and skip finished rows, so a rerun on a clone that holds the
# committed files would only re-read them. --fresh deletes each job's outputs first (use it on a disposable clone only).
fresh = "--fresh" in sys.argv
quick = "--quick" in sys.argv
if quick: JOBS = JOBS[:1]
os.makedirs(os.path.join(REPO, "results/qadv/extra_logs"), exist_ok=True)
env = dict(os.environ, PYTHONPATH=REPO, PYTHONHASHSEED="0", MPLBACKEND="Agg")
summary = []
for name, cmd, to in JOBS:
    if fresh:
        for fn in OUTS.get(name, []):
            if os.path.exists(os.path.join(REPO, A, fn)): os.remove(os.path.join(REPO, A, fn))
    t0 = time.time(); log = os.path.join(REPO, f"results/qadv/extra_logs/{name}.log")
    try:
        with open(log, "w") as f:
            rc = subprocess.run([sys.executable] + cmd, cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=to).returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    summary.append(dict(job=name, rc=rc, seconds=round(time.time() - t0)))
    print(summary[-1], flush=True)
json.dump(summary, open(os.path.join(REPO, f"results/qadv/extra_logs/summary_{g}.json"), "w"), indent=1)
sys.exit(0 if all(s["rc"] == 0 for s in summary) else 1)
