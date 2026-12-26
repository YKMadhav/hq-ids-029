# Independent Technical Audit Report — `hq-ids-029` (branch `audit-gemini`)

**Auditor:** Gemini (independent session)
**Baseline:** `HEAD` on `main` (commit prior to `audit-gemini` rerun)
**Data:** All 15 raw inputs + 2 derived UNSW-NB15 files staged via `reproduction/stage_data.py` and verified `ok` by SHA-256 (`data_manifest.json`).
**Hardware excluded:** Real IBM Quantum (`ibm_kingston`) outputs (`hardware_200pc.json`, `hardware_5pc.json`) were skipped by design (Rule 4).

---

## 1. Verdict

**Not reproduced bit-for-bit on arm64 macOS; core scientific negative conclusion holds, but 2 key matched-control confidence intervals flip back across zero.** Out of 55 compared result files, 4 were identical, 2 within `1e-6`, 2 within `1e-3`, 40 differed by `>1e-3`, and 7 had `STRUCTURE` differences; out of 467 paper macros, 402 matched, 13 differed in the last digit, and 52 were `DIFFERENT` (22 of 42 paper tables byte-identical). **Verifier exit code: `1`** (`VERDICT: NOT REPRODUCED`).

---

## 2. Discrepancies (Committed `main` vs Fresh arm64 Rerun)

| Item | Committed / Paper Value | Fresh arm64 Rerun Value | File | Severity |
|---|---|---|---|---|
| Verifier overall | Exit `0` expected for exact reproduction | Exit **`1`** (`52 DIFFERENT` macros, `7 STRUCTURE`, `40 >1e-3`, `20/42` tables differ) | `reproduction/logs/verification.json` | Changes numbers |
| 50+50 shot `Full - matched classical` 95% CI lower bound (short, 8 ep) | `-0.0006` (includes 0) | **`+0.0008`** (**excludes 0**, mean `+0.0095` vs `+0.0087`) | `paper/generated_numbers.tex` (`\scGapShortLoClassical`) | **Changes a conclusion** (confirms knife-edge instability; paper's first run was `+0.0003`) |
| 50+50 shot `Full - matched classical` 95% CI lower bound (long, 20 ep) | `-0.0002` (includes 0) | **`+0.0013`** (**excludes 0**, mean `+0.0049` vs `+0.0044`) | `paper/generated_numbers.tex` (`\scGapLongLoClassical`) | **Changes a conclusion** (confirms knife-edge instability; paper's first run was `+0.0027`) |
| `ablation_30seeds.csv` (`NF_CIC18 -> zeroshot_NF_UNSW`, seed 7, `xgb`) | `0.2401` AUC | **`0.7702`** AUC (diff `0.5301`; median AUC diff `0.00049`) | `quantum/results/ablation_30seeds.csv` | Changes a number (zero-shot tree split cliff) |
| `v3_novelty.csv` (`BruteForce -> NF3_CIC18`, seed 0, `seen`, `k=0`, `xgb`) | `0.0000` TPR | **`0.9737`** TPR (AUC `0.8002`; median AUC diff `0.00181`) | `benchmark/results/v3_novelty.csv` | Changes a number (zero-shot threshold cliff) |
| `\scLosoRaw` / `\scLosoBest` / `\scLosoDann` | `0.618` / `0.630` / `0.445` | `0.595` / `0.603` / `0.448` | `benchmark/results/v3_invariant.csv` | Changes a number |
| `\scNovRem` / `\scNovKept` / `\scNovP` | `0.608` / `0.615` / `0.74` | `0.604` / `0.606` / `0.82` | `benchmark/results/v3_novelty.csv` | Changes a number (same null conclusion) |
| `\qZsFb` / `\qZsFbMax` / `\qZsFf` | `+0.0079` / `+0.259` / `+0.0009` | `+0.0032` / `+0.231` / `+0.0064` | `quantum/results/ablation_stats.csv` | Changes a number |
| `\qNoiseMax` / `\qSwFrMax` / `\qCtrlClsMax` / `\qKernHi` | `0.0001` / `0.0024` / `+0.0037` / `+0.0018` | `0.0003` / `0.0019` / `+0.0030` / `+0.0015` | `quantum/results/*.csv` | Changes a number (same null conclusion) |
| `\xTopCicShare` / `\xEvLogHi` / `\xCalFprB` / `\xActUnc` | `75` / `45` / `5.6` / `0.80` | `80` / `48` / `5.2` / `0.77` | `classical/netflow_dir/*`, `classical/directions/*` | Changes a number |
| `classical/calib/calibration_all.csv` | Previously unreproduced (Dec 8 commit) | **Max diff `4.81e-07`** vs `main` regenerated file | `classical/calib/calibration_all.csv` | Confirmed fixed on `main` |
| `classical/transfer/transfer_fix_all.csv` | Previously unreproduced (Dec 8 commit) | **Max diff `1.64e-06`** vs `main` regenerated file | `classical/transfer/transfer_fix_all.csv` | Confirmed fixed on `main` |
| `classical/ton/ton_cross_all.csv` | Previously unreproduced (Dec 8 commit) | **Max diff `0.0405`** vs `main` regenerated file | `classical/ton/ton_cross_all.csv` | Changes a number (matches known `~0.04`) |
| `pytest -q tests` count | Auditor prompt: `17`; `REPRODUCE.md`: `18` | `18 passed` | `tests/` | Cosmetic |

---

## 3. Errors Found in Code, Statistics, and Text

1. **Transductive normalization / preprocessing leakage in `classical/calib_group.py` (lines 32–46)** — *Certain.* `z(feats(A))` normalizes source before train/val split; `z(feats(B))` normalizes the entire target set (including `tc` and `rest` test rows). *Fix:* fit scalers strictly on `ia` (or `ia` + `tf`).
2. **Transductive target normalization in `classical/transfer_fix.py` (lines 55–64) and `quantum/run_fewlabel.py` (line 18)** — *Certain.* Scalers, quantiles, and covariances are fit on the entire target dataset `B` including evaluation rows (disclosed in paper Threats to Validity for `run_fewlabel.py`). *Fix:* label all affected tables explicitly as transductive or separate an unlabelled calibration pool.
3. **Inconsistent deduplication & label-conflict handling after 10-feature projection** — *Certain.* In `classical/calib_group.py` (17–26), `classical/ton_cross.py` (55–61), and `classical/transfer_fix.py` (25–38), `CIa` calls `.drop_duplicates()` without dropping label conflicts; `UNa` and `TONa` are not re-deduplicated on the 10 aligned features `AL`. *Fix:* drop label conflicts and deduplicate on `AL` for all three datasets after `derive(...)`.
4. **Residual duplicates in legacy NetFlow-v2 loader (`quantum/qcommon.py`, lines 19–20)** — *Certain.* Calls `.drop_duplicates()` before dropping `Attack` (disclosed in Threats to Validity and bounded by `run_ablation_featdedup.py`). *Fix:* drop `Attack`, remove conflicting labels, then deduplicate on feature columns before splitting.
5. **Missing `random_state` on `XGBClassifier`** — *Certain.* `classical/calib_group.py` lines 66 and 71, and `classical/ton_cross.py` line 44. *Fix:* pass explicit `random_state`.
6. **Latent sign-hiding bug in `aucDiffHqMlp` (`scripts/generate_paper_numbers.py`, line 153)** — *Certain.* Uses `abs(round(...) - round(...))` while prose states `"above the MLP's"`. *Fix:* remove `abs()` and print signed `{:+.3f}`.
7. **Hardcoded constants bypassing result files** — *Certain.* `scripts/generate_paper_numbers.py` line 365 hardcodes `qrFrames=184850` and `qrWindows=3697`; `paper/paper.tex` contains un-macro'd typed numbers (`"94 per cent"`, `"67 per cent"`, `"32 per cent"`, `"890 trainable parameters"`, and hardcoded counts in `tab:repro`) that bypass `tests/test_paper_numbers.py`. *Fix:* generate from result files and extend regex checks to integer percentages.
8. **`tests/test_leakage.py` coverage gap** — *Certain.* Only checks `data/real_flows.csv`, does not assert train/val/test row disjointness directly, and does not cover `classical/`, `benchmark/`, or `quantum/`. *Fix:* add disjointness assertions and tests for rebuilt loaders.
9. **`reproduction/smoke_test.py` line 32 git-worktree bug** — *Certain.* Checks `os.path.isdir('.git')`, which is `False` inside a git worktree (where `.git` is a file), so partial outputs are not restored. *Fix:* check `os.path.exists('.git')` or run `git rev-parse --is-inside-work-tree`.

### Independent Verification Checks That Passed
- **Holm-corrected p-values (hand-recomputed):** `ablation_stats.csv` (`metric=auc, a=full, b=bypass, m=10`) matches to `<=6.2e-17`; `fewlabel_stats.csv` (`a=full, b=xgb, m=2`) matches exactly (`raw_p=0.0625, p_holm=0.125`).
- **Duplicate rates on `data/real_flows.csv`:** `571` exact duplicates on 42 cols, `656` on 39 numeric cols, `1` conflicting group on both, and `166/1000 (16.60%)` test twins on seed 42 un-deduplicated split.
- **Abstract tracing:** `HybridQNN` `84.11 ± 1.05%` (`0.970` AUC), `ClassicalMLP` `84.09 ± 0.97%` (`0.967` AUC), `XGBoost` `86.35%` (`0.981` AUC), `Stump` `74.88%`, official test twin fraction `10.37%` (`73,791/82,332`), and NetFlow-v3 survival rates `3.98%`–`72.08%` all match their source files.
- **Hardware JSON consistency:** `hardware_200pc.json` has `400` circuits, `meta.idx` length `400`, and `1000` shots per circuit.

---

## 4. Stages That Completed, Failed, or Could Not Run

All **37 executed stages** of the rebuilt pipeline exited with code `0` (**`failed stages: none`**):
- `checks` (4/4): `env` (0 s), `data_check` (0 s), `tests` (12 s, 18 passed), `sim_check` (6 s) — **19 s total**
- `benchmark` (7/7): `b_e1` (160 s), `b_e2` (2697 s), `b_e3` (214 s), `b_v3_e1` (81 s), `b_v3_novelty` (352 s), `b_v3_invariant` (1890 s), `b_v3_gap` (1761 s) — **1 h 59 m 15 s total**
- `classical` (12/12): `c_pipeline` (3177 s), `c_tune` (2417 s), `c_dir_unsup` (21 s), `c_dir_thresh` (178 s), `c_dir_extra` (828 s), `c_dir_artifact` (30 s), `c_dir_seeds` (532 s), `c_ton` (389 s), `c_transfer` (73 s), `c_calib` (71 s), `c_netflow` (3562 s), `c_netflow_dir` (10698 s) — **6 h 6 m 15 s total**
- `quantum` + `hardware_local` (13/13; all 5 resumable CSVs deleted prior to running): `q_ablation` (5351 s), `q_v2dup` (6 s), `q_featdedup` (81 s), `q_control` (175 s), `q_kernel` (251 s), `q_sweep` (39849 s), `q_noise` (2612 s), `q_fewlabel` (9830 s), `q_novel` (16942 s), `q_novel2` (28177 s), `q_stats` (331 s), `hw_inputs` (329 s), `hw_ideal_noisy` (1308 s) — **29 h 14 m 0 s total**
- `paper` (1/2): `p_numbers` (14 s) — OK

Not run / could not run:
- `o_reproduce` (original Python 3.11 `reproduce.sh`) and `run_qadv_extra.py --fresh`: not executed in this run to avoid overwriting original-pipeline baselines without a separate Python 3.11 environment pass.
- `p_pdf`: skipped (`latexmk` not required to verify numbers).
- `qadv/` scripts requiring unreleased inputs: `item4_zeroday` (PQC mode), `item5_drift.py`, `item5_cic2017_*.py`, `item6_cic2017_supervised_temporal.py` (CIC-PQC_OAV / time-ordered CIC files), `qkd_real.py` (QKD telemetry CSV), `handshake_sizes.py` (OpenSSL ≥ 3.5), `check_real_trace.py` (pcap trace), `qstate/hw_run` (IBM hardware/API key, excluded by Rule 4).

---

## 5. Environment (`reproduction/logs/env.json`) and Wall-Clock Time

```json
{
 "python": "3.13.9",
 "platform": "macOS-27.2-arm64-arm-64bit-Mach-O",
 "machine": "arm64",
 "cpu_count": 8,
 "packages": {
  "numpy": "2.5.3",
  "pandas": "3.0.5",
  "scipy": "1.18.1",
  "scikit-learn": "1.9.1",
  "xgboost": "3.4.1",
  "torch": "2.15.0",
  "pennylane": "0.45.1",
  "qiskit": "2.6.3",
  "qiskit-aer": "0.18.4",
  "qiskit-ibm-runtime": "0.52.1",
  "matplotlib": "3.11.2",
  "pytest": "9.1.1"
 }
}
```

Package versions match `reproduction/requirements-rebuilt.txt` **exactly**. Groups `classical`, `benchmark`, and `quantum + hardware_local` ran in parallel across 8 cores; longest wall-clock group was `quantum + hardware_local` (**29 h 14 m 0 s**, dominated by `q_sweep`, `q_novel`, `q_novel2`, likely lengthened by laptop throttling/sleep during the run).

---

## 6. Things Not Checked and Why

- **Original pipeline (`o_reproduce`, Python 3.11 `reproduce.sh`)** and **`run_qadv_extra.py --fresh`**: not executed in this pass.
- **Adversarial checks E.1 (perturbed seed rerun) and E.2 (training-label shuffle rerun on full datasets)**: not executed beyond the committed `stress_test_report.json` and the 30-seed/10-seed cross-platform comparison already surfaced above.
- **Real IBM hardware re-execution (`hardware_200pc.json`, `hardware_5pc.json`)**: excluded by Rule 4.
- **Bibliography external verification**: not performed (offline audit).
