# Audit of hq-ids-029: final report (audited commit 344396d)

Supersedes the earlier AUDIT_REPORT_A_B.md where they differ. Static findings (A) are carried over from that report; the full rerun (C, D) and adversarial checks (E) are new here.

## 1. Verdict

**`verify_reproduction.py` exit code: 1, "NOT REPRODUCED".** Every stage ran to completion with exit 0 (classical, benchmark, quantum, hardware_local, `o_reproduce`, `p_numbers`, `p_pdf`), so this is a numeric non-reproduction, not a crash.

- 54 result files compared with git HEAD: 20 identical, 2 at <=1e-9, 1 at <=1e-6, 2 at <=1e-3, **26 above 1e-3**, 3 STRUCTURE. The two real-hardware JSONs were skipped by design.
- Paper macros: 444 committed; **66 DIFFERENT**, 15 last-digit, 363 same. 20 of 42 generated paper tables are byte-identical.
- **A headline number does not reproduce.** The original pipeline (Python 3.11, this Linux x86-64 container, 2 CPUs) gives hybrid **83.38** vs MLP **84.76**, gap **-1.38**. The committed paper value is 84.11 vs 84.09, gap **+0.01**. My rerun equals the author's "first run" (bundle upload1), not the committed run.
- This is consistent with the author's own disclosure that the sign of the gap depends on the platform. The abstract and the "second platform" wording must still be fixed (see section 3).

Nothing was committed or pushed. Local branch is 0 commits ahead of `origin/main`; the reflog holds only the clone and one fast-forward pull. 103 tracked files are modified in my scratch clone only, because `run_all.py` overwrites results in place.

## 2. Discrepancies

| Item | Paper (committed) | Rerun | File | Severity |
|---|---|---|---|---|
| Hybrid accuracy `\accHqnn` | 84.11 | 83.38 | results/PAPER_NUMBERS.json | **changes a conclusion** |
| MLP accuracy `\accMlp` | 84.09 | 84.76 | same | changes a number |
| Hybrid minus MLP `\bootDiffHqnnMlp` | +0.01 | **-1.38** | same | **changes a conclusion** (sign flip) |
| Bypass accuracy `\accByp` | 85.82 | 84.53 | same | changes a number |
| Frozen accuracy `\accFrz` | 84.09 | 85.60 | same | changes a number |
| p, full vs bypass `\pFullByp` | 0.391 | **0.015** | same | **changes a conclusion** (not significant -> significant) |
| p, full vs frozen `\pFullFrz` | 0.651 | **0.007** | same | **changes a conclusion** |
| p, official vs bypass `\pOffByp` | 0.058 | 0.077 | same | changes a number |
| MLP-full accuracy `\accMlpFull` | 84.75 | 85.98 | same | changes a number |
| AUC diff hybrid-MLP `\aucDiffHqMlp` | 0.003 | 0.001 | same | cosmetic (direction kept) |
| Permutation importance ranks 2 and 3 | swin, ct_state_ttl | sttl, swin | `\permFeatTwo`, `\permFeatThree` | changes a number |
| `q_ablation` single-seed rows | committed | 864 of 1,200 rows differ >1e-6 (AUC up to 0.11) | quantum/results/ablation_30seeds.csv | changes a number; 30-seed means move by at most 0.0071 (median 0.00006) |
| `\qZsFb`, `\qZsFf`, `\qZsXf` | +0.0079, +0.0009, -0.0713 | +0.0111, +0.0031, -0.0735 | quantum zero-shot | changes a number |
| Hardware-sim MAE `\maeNoisyLo`, `\scHwAucNoisy` | 0.061, 0.9186 | 0.066, 0.9171 | hw_package | cosmetic |
| `netflow_cross_all.csv` | committed | 12 of 432 rows differ >1e-3, max 0.008 | classical/netflow | changes a number (unlisted in paper) |
| `active_labelling.csv` | committed | max diff 1.0 | classical/netflow_dir | changes a number |
| `directions/extra.csv` | committed | max diff 67.6 (non-AUC column) | classical/directions | needs author check |
| v3 files (`v3_gap`, `v3_novelty`, `e3_family`, `e3_loso`, `v3_invariant`) | committed | max diff 0.47, 0.49, 0.15, 0.16, 0.16 | benchmark/results | changes a number; ranks to be checked |
| `scGap*` macros (about 25) | e.g. 0.9438 | 0.9441 | benchmark | cosmetic (3rd to 4th decimal) |
| `results_summary.csv` | committed | text/label columns differ; logreg acc 0.8705 vs 0.8706 | classical/results | cosmetic |

The three author-flagged files do **not** show the first-run discrepancy here: `calibration_all.csv` is identical, `ton_cross_all.csv` max diff 1.4e-6, `transfer_fix_all.csv` max diff 2.7e-8. My earlier scratch reruns reproduced all three bit-exactly. The Dec-8 first-run versions (git e16a069, f4cd940, 4681c95) differ in exactly 37/180, 93/210, 8/85 rows, matching the paper's counts. The cause is not proven (UNSW-trained rows only, same frame size 152,825, same attack rate; a row-order change moves 35/180 rows but does not recreate the first run).

## 3. Errors found

Static findings carried from the first report. Confidence in brackets.

1. **paper.tex abstract**: attributes the -1.38 gap to "a second platform". My rerun on one fixed platform and the Python-3.11 pinned pipeline gives -1.38, and the committed +0.01 came from the other run. Say which platform gives which sign. [high]
2. **paper.tex:60**: describes a t-interval; `quantum/stats_generic.py:12-19` uses a 2000-resample percentile bootstrap. [high]
3. **scripts/generate_paper_numbers.py:475, 480-501**: `qrFrames=184850`, `qrWindows=3697` hard-coded; about 48 `rr*` macros come from hand-typed `reproduction/rerun_comparison.json`; Table tab:repro (paper.tex:300-311) is typed. Contribution (iv) still says "every number is machine-generated". [high]
4. **tests/test_paper_numbers.py**: regexes catch only decimals and "N of M", so typed integers and percentages escape (paper.tex:164 "94 / 67 / 32 per cent", :175, :251 "890"). RandomForest 0.6705 contradicts "below 67 per cent". [high]
5. **quantum/run_fewlabel.py**: normalises the target using whole-target statistics (transductive); the paper does not disclose it. [medium]
6. **scripts/run_official_heldout_eval.py (`row_hashes`), experiments/common.py (`deduplicate_flows`)**: dedup on 42 columns while models use 39 numeric features. After dedup, 124 test flows (0.17%) still have an identical 39-feature twin in the pool; 303 pool rows are duplicated in feature space. The sample has 571 duplicate rows on 42 columns but 656 on the 39 model features. Legacy v2 samples keep 1,836 (4.8%, NF-UNSW) and 2,095 (1.9%, NF-CIC18) duplicate rows. No label conflicts. [high]
7. **classical/tune.py:53**: `except Exception as e: auc = -1` silently swallows fit errors. [high]
8. **tests/test_leakage.py**: covers only the original 5,000-flow sample; the scaler test cannot fail for a leaking experiment script. [high]
9. **quantum/run_ablation.py** (also `param_budget.py`, `qubo_featsel.py`): resumes from existing output; `run_all.py` clears it first, so this only bites a hand run. [high]
10. Abstract "consistent AUC edge" is direction-only (0.0004-0.0037); Holm verdicts differ between 30-seed halves for 3 of 16 in-domain comparisons. [medium]
11. Interpretation: hybrid is significantly *worse* than the MLP head on UNSW_orig (mean diff -0.00085, p_holm 0.013) and the classical layer is significantly worse than bypass on NF_CIC18 (my own signed-rank + Holm matches all 20 repo p and p_holm values to 6 decimals). [high]
12. 127 Python files parse; pyflakes found only unused locals; no undefined names. Bare `except Exception` blocks also in `run_everything.py:41`, `src/classical_models.py:33,48`, `hw_package/run_ibm.py:65,67`, `scripts/write_run_manifest.py`. [medium]

## 4. Stages failed or could not run

All 37 stages in `run_all.py --list` were attempted except as listed. Runtime per stage is from `reproduction/logs/summary.json` and the chain logs.

- **Reproduced bit-exactly or within 1e-6:** `c_calib`, `c_ton`, `c_transfer` (own reruns and run_all).
- **Ran OK, output differs (above 1e-3):** `c_pipeline`, `c_tune`, `c_dir_*`, `c_netflow`, `c_netflow_dir`, `b_*` (v3 files), `q_ablation`, `q_control`, `q_kernel`, `q_sweep`, `q_noise`, `q_fewlabel`, `q_novel`, `q_novel2`, `q_stats`, `o_reproduce`.
- **Ran OK, matches:** `sim_check`, `hw_inputs`, `hw_ideal_noisy` (structure differs in `noisy_200pc.json`: keys differ), `p_numbers`, `p_pdf` (latexmk said `paper.pdf` up to date; paper.tex unchanged, so the PDF was not rebuilt from the new macros).
- **Could not run (missing input, cannot be obtained here):** qadv `item5_drift` (CIC2018 sample), `item5_cic2017_*` and `item6_*` (private per-day CIC-IDS2017), `handshake_sizes` (OpenSSL 3.5), `check_real_trace` (pcap), `qkd_real` (QBER data), CIC-PQC_OAV, IBM hardware (not run by rule: no account or API key used).
- **Not run:** `run_qadv_extra.py --fresh` (groups a, pb, qs). I did not run `smoke_test.py` to completion (stopped at `b_e3`; no FAILED stage before then), and Task B `pytest` passed 18 (expected 17).

## 5. Environment and wall-clock

Rebuilt pipeline: Python 3.13.18, Linux-6.18.44 x86_64, glibc 2.39, 2 CPUs; numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1, xgboost 3.4.1, torch 2.15.0, pennylane 0.45.1, qiskit 2.6.3, qiskit-aer 0.18.4, qiskit-ibm-runtime 0.52.1, matplotlib 3.11.2, pytest 9.1.1. Original pipeline: `/usr/bin/python3.11`, `.venv` created by `reproduce.sh`. `PYTHONHASHSEED=0`, `OMP_NUM_THREADS=2`. All 15 data files match manifest SHA-256.

Compute time: classical about 1 h 20 min, benchmark about 53 min, quantum about 3 h 55 min (q_sweep 6,518 s), hardware_local 85 s, `o_reproduce` 18,516 s (5 h 9 min), paper 28 s. About 11.5 h of compute, spread over several sessions because the sandbox kills background jobs when idle.

## 6. Things I could not check

- Whether the sign flip (+0.01 vs -1.38) is caused by Python/BLAS/torch version or the CPU. I ran one platform. The committed run and the bundle upload2 give +0.01; this rerun and bundle upload1 give -1.38.
- The cause of the first-run difference in the three classical files.
- qadv scripts needing data I don't have; real QKD telemetry; real hardware.
- The Sciammarelli quote (160 train / 40 test) against its source; seed-replication counts (126/41) from the second-platform, 60-seed and Mac bundles.
- Whether the rebuilt macros `pFullByp` (0.015) and `pFullFrz` (0.007) are specific to this platform; the paper text may describe them as not significant, which I did not re-read against the new values.

Nothing here edits a result file, the paper or a script; the evidence is the verifier output (`reproduction/logs/verification.json`, `macro_comparison.csv`) in my scratch clone.
