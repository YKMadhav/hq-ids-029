"""Rerun the qadv scripts that reproduce.sh Step 15 does not run, and that need only the 15 input files.
Usage: PYTHONPATH=. python reproduction/run_qadv_extra.py [--quick]
Each script gets its own log in results/qadv/extra_logs/. A failure is recorded, and the run continues.
NOT rerun here (reason): item4 pqc, item5_*, item6 (need CIC-PQC_OAV / time-ordered CIC-IDS files that are not
inputs); qkd_* (need real QKD telemetry CSV); qstate/hw_run (needs IBM hardware); handshake_sizes (needs OpenSSL>=3.5);
param_budget*, qstate/sweep|scaling|confirm|final_checks (the exact arguments of the committed runs are not recorded)."""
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
quick = "--quick" in sys.argv
if quick: JOBS = JOBS[:1]
os.makedirs(os.path.join(REPO, "results/qadv/extra_logs"), exist_ok=True)
env = dict(os.environ, PYTHONPATH=REPO, PYTHONHASHSEED="0", MPLBACKEND="Agg")
summary = []
for name, cmd, to in JOBS:
    t0 = time.time(); log = os.path.join(REPO, f"results/qadv/extra_logs/{name}.log")
    try:
        with open(log, "w") as f:
            rc = subprocess.run([sys.executable] + cmd, cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=to).returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    summary.append(dict(job=name, rc=rc, seconds=round(time.time() - t0)))
    print(summary[-1], flush=True)
json.dump(summary, open(os.path.join(REPO, "results/qadv/extra_logs/summary.json"), "w"), indent=1)
sys.exit(0 if all(s["rc"] == 0 for s in summary) else 1)
