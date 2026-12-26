# HQ-IDS-029: stage-by-stage research audit

Date: 2026-12-26. Commit audited: `747d757` (`main`).

**Independence limit.** The auditor (Claude) also wrote much of this code and paper. Treat this as a
self-audit. Evidence is from reading code and archived outputs; no experiment was rerun for it.

`SCIENTIFIC_STATUS.md` is not treated as the higher authority: its warnings predate the rebuilt
pipeline and it is now marked superseded.

## 1. Executive verdict

**Conditionally usable after corrections**, as a negative-result paper. The central conclusion (no
evidence that the trained circuit helps) holds in all four runs of the original pipeline and against
the matched controls. The gaps that block submission: exact numbers depend on the platform, one
tuning protocol used test rows, the test set was looked at throughout development, no success
criterion was fixed in advance for the main study, and `README.md` contradicts itself.

## 2. Audit table

| Stage | Requirement | Evidence | Status | Severity | Action |
|---|---|---|---|---|---|
| A Framing | Metric, false-positive budget and success rule fixed before testing | Pre-registrations exist only under `qadv/`; none for the main binary task | Missing | High | State that the main study was not pre-registered |
| A Framing | No overclaim | `paper/paper.tex` abstract and Conclusion report a negative result | Implemented and executed | Low | None |
| A Framing | Documents agree | `README.md` mixes "authoritative" status, "do not cite ... await rerun", and line 21 "trails a classical MLP" (not true on every platform) | Fails | High | Rewrite the status section |
| B Data | Provenance and hashes | `results/RUN_MANIFEST.json`, `datasets/README.md`; aligned UNSW/CIC fields declared not equivalent in `data/` | Implemented and executed | Medium | None |
| B Data | Licence for code and redistributed samples | No `LICENSE` file; `datasets/SAMPLES.md:61` UQ pages silent on redistribution; `data/real_flows.csv` is tracked | Missing | High | Add a code licence; resolve redistribution |
| B Data | Features available at prediction time | TTL and window fields act as testbed signatures (paper, attack-family and testbed paragraph); `DNS_QUERY_ID` is not discussed in the paper | Fails | Medium | Disclose and run a no-testbed-feature variant |
| C Cleaning | Split before fitted preprocessing | `experiments/common.py:128`, `src/data_loader.py:475-499`; `tests/test_leakage.py:73` | Implemented and executed | Low | Extend tests to the rebuilt loaders |
| C Cleaning | Duplicates handled | `experiments/common.py:69-82`; `results/dedup_space_check.json` (124 test flows keep a numeric twin) | Implemented and executed | Medium | Report the numeric-space variant |
| C Cleaning | Label conflicts handled scientifically | `experiments/common.py:75-82` keeps the first label | Fails | Medium | Disclose counts or drop conflicting groups |
| C Cleaning | No transductive statistics | `classical/calib_group.py:29`, `classical/transfer_fix.py:37`, `quantum/run_fewlabel.py:18` normalise the target with its own statistics | Implemented and executed | Medium | Disclose for all three, not only few-label |
| C Cleaning | Feature selection inside folds | `benchmark/run_benchmark.py:27-30` ranks features on all training data before cross-validation | Fails | Low | Nest it or label the result exploratory |
| D Splits | Test sealed from tuning | `classical/tune.py:23,42` pools official train and test before splitting | Fails | High | Re-tune on official train only |
| D Splits | Test set unseen during design | Protocol revised repeatedly after results (`archive/`, git history) | Fails | High | State it; confirm on data not yet used |
| D Splits | Random, official, held-out-family, cross-dataset separated | `paper/paper.tex` sections and tables | Implemented and executed | Low | None |
| E Models | Trivial and strong baselines | Majority, stump, random forest, XGBoost, MLP | Implemented and executed | Low | None |
| E Models | Circuit controls | Bypass, frozen, 12-parameter classical, MLP head (`quantum/run_control.py`) | Implemented and executed | Low | None |
| E Models | Equal tuning budgets | Hybrid and MLP recipes differ (stated); `qadv/item6_cic2017_supervised_temporal.py` 21 vs 15 grid points | Implemented and executed | Medium | Disclose the item 6 grid |
| F Metrics | IDS metrics | Accuracy, balanced accuracy, MCC, AUC, FPR, calibration, latency | Implemented and executed | Medium | Add PR-AUC (absent from the paper) and alert volume |
| F Metrics | Usable false-positive rate | Official split, threshold 0.5: 26.6% to 31.6% FPR (`paper/tab_primary.tex`); 1% target missed after calibration | Fails | High | Say the detectors are not deployable |
| G Statistics | Correct units and tests | Test-set bootstrap, seed intervals, Holm; five seeds cannot give Wilcoxon p below 0.0625 | Implemented and executed | Medium | State the floor and the Holm families |
| G Statistics | Stable significance | Circuit p-values 0.007 to 0.866 by platform (`paper/tab_platforms.tex`) | Fails | High | Keep claims to effect ranges |
| H Quantum | Ideal, noisy, hardware separated | `quantum/hw_package/run_ibm.py:33,38,55`; `results/*.json` | Implemented and executed | Low | None |
| H Quantum | Hardware metadata | `hardware_200pc.json` `meta` keeps jobs, shots, backend, usage; no calibration snapshot or transpiled circuit | Missing | Medium | Add from the IBM job records if still available |
| H Quantum | Mitigation is hardware-calibrated | `src/error_mitigation.py:60-61` inverts an assumed matrix and says so | Implemented and executed | Low | Never call it hardware mitigation |
| I Reproducibility | Clean machine reproduces tables | Four reruns; none reproduced everything (`reproduction/replication_runs/`) | Fails | High | Publish ranges; ship a container image |
| I Reproducibility | No hand-typed numbers | `reproduction/rerun_comparison.json`, table `tab:repro`, `qrFrames`/`qrWindows` in `scripts/generate_paper_numbers.py` | Fails | Medium | Generate them |
| I Reproducibility | Continuous integration | No `.github/workflows` | Missing | Low | Add a test run |
| J Robustness | Unseen networks, families, drift, evasion | Cross-dataset, leave-one-family-out, CIC-IDS2017 day drift, evasion table | Implemented and executed | Medium | No temporal split on the main task; say so |

Not verified: every script under `qadv/` that needs unreleased data; real QKD telemetry; the large
reruns differences in `classical/netflow_dir/active_labelling.csv` and
`classical/directions/extra.csv` reported by one auditor.

## 3. Claims matrix

| Claim | Artifact | Current? | Justified? | Safe wording |
|---|---|---|---|---|
| Common protocol is contaminated by duplicates | `experiments/common.py`, abstract | Current | Yes | "571 of 5,000 sampled flows repeat another on the full record (656 on model inputs)." |
| Hybrid vs MLP | `paper/tab_platforms.tex` | Current | Yes, as a range | "The gap ran from -1.38 to +0.01 points across four runs; we find no advantage." |
| XGBoost is best | `paper/tab_primary.tex` | Current | Yes, on this split | "XGBoost had the highest accuracy (86.35%) on the official split." |
| Training the circuit does not help | ablation tables, controls | Current | Yes; "does not reduce accuracy" is not safe | "On no platform was the trained circuit significantly better than the bypassed or frozen control." |
| Small edge over the matched classical layer | `results/seed60_edge.csv` | Current | Partly | "At most 0.0029 AUC in 60-seed means, negative in many seeds; not a quantum effect." |
| Failure on new networks is consistent with source shift | NetFlow tables | Current | Yes, worded as "consistent with" | Keep. |
| A few target labels restore AUC | few-label tables | Current | Yes, with the normalisation caveat | Add "using target-set normalisation" where it applies. |
| Hardware behaves as in simulation | `quantum/hw_package/results/` | Current | Yes, for one backend and one run | "On one device, 400 circuits, AUC 0.9179 vs 0.9165 exact." |
| Only advantage is on quantum-state input | `qadv/qstate/` | Current | Simulation only | "In a simulated prior of our own design; it does not survive a current noise model." |
| Older reports and accuracies near 93% | `PROJECT_FINAL_REPORT.md`, `archive/` | Superseded | No | Do not cite. |

## 4. Do not claim

1. Quantum advantage, speed-up or superiority on classical flow data.
2. That the hybrid is equivalent to, better than, or worse than the MLP as a platform-free fact.
3. Deployment readiness (false-positive rate above 25% at the default threshold).
4. Zero-day detection in general (only the listed families, partly a threshold effect).
5. Hardware-calibrated error mitigation.
6. Full reproducibility, or that every number is machine-generated.
7. That results are pre-registered, outside the named `qadv` studies.
8. That the test set was sealed.

## 5. Minimum publication gate

1. Fix `README.md`; add `LICENSE`.
2. Re-tune protocol B on official training rows only and regenerate its tables.
3. State in the paper: no pre-registration for the main study, test set seen during design,
   label-conflict rule, all transductive normalisations, the p floor of 0.0625.
4. Add PR-AUC; run the no-testbed-feature variant.
5. Generate the remaining hand-typed numbers; extend leakage tests to the rebuilt loaders.
6. Explain or disclose the two unexplained result files.
7. Settle redistribution of the NetFlow samples before any public release of them.

## 6. Final recommendation

**A negative-result paper** (a leakage audit plus a controlled hybrid-QML benchmark). It is not a
quantum-advantage paper.
