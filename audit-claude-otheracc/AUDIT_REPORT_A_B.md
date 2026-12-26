# Audit report, tasks A and B (interim) - hq-ids-029, branch main, HEAD d7d707d

Scope done: A (static review), B (environment + pytest), plus three targeted reruns and the E3 duplicate-rate checks.
Not done: B smoke test, C full rerun, `verify_reproduction.py`, D, E1, E2, E4, E5. No repo file was edited; scratch work is outside the clone.

## 1. Verdict
Not yet decidable: the full rerun and the verifier (exit code) have not been run. What was checked reproduces: the three stages the paper calls unreproducible match the committed files at HEAD bit-exactly (0.0 difference), and the UNSW partition sizes behind the abstract reproduce exactly (99,738 / 73,791).
Text and statistics problems exist that do not need the rerun to see (section 3).

## 2. Discrepancies
| # | Item | Paper / repo value | My value | Where | Severity |
|---|---|---|---|---|---|
| 1 | Test count | 17 passed (REPRODUCE.md, prompt) | 18 passed (9+5+4) | tests/ | cosmetic |
| 2 | Test flows with a twin in the training pool after the paper's dedup | disjoint ("asserted in code") | 124 test flows (0.17%); 303 duplicated pool rows, on the 39 model features | scripts/run_official_heldout_eval.py:68-69,119 | changes a number (tiny) |
| 3 | Duplicate rows in 5,000-flow sample | sampleDupRows = 571 | 571 on 42 columns (39 + proto/service/state); **656** on the 39 features the models use | experiments/common.py:82 | changes a number |
| 4 | Abstract: "on a second platform the mean gap was -1.38" | -1.38 | -1.38 is the FIRST (committed, env unrecorded) run; the second-platform/primary gap is +0.01 | paper.tex abstract; rrFirstGap | changes a number's attribution |
| 5 | Contribution (iv): "two independent end-to-end runs are bit-identical" | bit-identical | Reproducibility section: 41 of 126 numbers differ beyond last digit | paper.tex:32 vs 297-311 | changes a conclusion about reproducibility |
| 6 | "every other model stays below 67 per cent" (T2 intercept) | <67 | RandomForest 0.6705 | paper.tex:164, results/qadv/qkd_real_*.csv | cosmetic |
| 7 | Three "unreproducible" files | do not reproduce | At HEAD all three reproduce exactly (transfer 180 rows, calibration 210, ton 85: max diff 0.0). The Dec 8 first-run versions (git e16a069, f4cd940, 4681c95) differ: 37/180, 93/210, 8/85 rows by >0.01 - the paper's counts are right | classical/ | changes the stated status (see 3.1) |
| 8 | Legacy v2 samples "deduplicated" (quantum stages) | deduplicated | After the code's drop_duplicates (all columns incl. Attack): NF-UNSW 1,836 rows (4.8%) and NF-CIC18 2,095 rows (1.9%) still share a feature vector with another row; no label conflicts | benchmark/../quantum/qcommon.py:19, run_ablation.py | changes a number (small) |

## 3. Errors found (confidence in brackets)
3.1 **The "three files" claim is stale/misleading (high).** HEAD files = Kaggle regenerated values (commit 0e23a4b) and reproduce bit-exactly on Python 3.13.18, xgboost 3.4.1, pandas 3.0.5, x86-64, 2 cores. Only the overwritten Dec 8 files differ. In all three, every differing row involves UNSW as the *training source*: UNSW->CIC, UNSW->TON (transfer 28 AUC rows, ton 8 rows, calibration also CIC/TON->UNSW). CIC<->TON rows are identical to 0.000. Aligned UNSW size (152,825) and attack rate (0.441858) equal the Dec 8 audit, ToN dedup counts equal (190,474 / 93,726). Scripts unchanged in git since Dec 8. So the cause is in the UNSW frame (values or order) of the first run, not the XGBoost version. Reordering UNSW rows (test file first) changes 35/180 rows vs HEAD but does not recreate the first-run file, so order sensitivity is real, the cause is not proven. Suggested fix: reword paper.tex:319 and the auditor prompt to say "first-run files from Dec 8 are not reproducible; HEAD files are".
3.2 **rr* numbers are hand-typed (high).** ~48 macros come from reproduction/rerun_comparison.json (typed by hand, generator scripts/generate_paper_numbers.py:480-501); Table tab:repro (paper.tex:300-311) holds typed integers. Neither is checked by verify_reproduction nor by tests. Contradicts "every number is generated". Fix: compute them from the compared CSVs or say they are manual.
3.3 **Test blind spot (high).** tests/test_paper_numbers.py regexes only decimals and "N of M"; typed integers/percentages slip through: "94", "67", "32 per cent" (paper.tex:164), "three to six per cent" (175), "890 parameters" (251), generator hardcodes qrFrames=184850, qrWindows=3697 (generate_paper_numbers.py:475).
3.4 **Interval method mismatch (high).** paper.tex:60 describes a t-interval over seeds; quantum/stats_generic.py:13 uses a percentile bootstrap over 5-60 seed differences (anti-conservative at n=5). Holm itself is correct (stats_generic.py:16-19) and is applied within each (a,b) comparison, as the paper says. Wilcoxon n>=5 check is made before zeros are dropped (line 12-13).
3.5 **Dedup space mismatch (high).** deduplicate_flows hashes 42 columns, models use 39. Items 2, 3 above. Fix: hash only model features, or assert disjointness on them. Label-conflict groups are kept (230 conflicting groups in training) in the original pipeline, unlike the rebuilt ones.
3.6 **Transductive target normalisation in few-label stages (medium).** quantum/run_fewlabel.py:20 standardises the target with statistics of the whole target set, including evaluation flows; zero-shot arms use source statistics, so zero-shot vs few-label is confounded. Not stated in the paper. Equal for all models, so it does not bias the hybrid-vs-control comparison.
3.7 **Leakage tests are narrow (medium).** tests/test_leakage.py covers only the original 5,000-flow pipeline; test_scaler_fitted... fits twice and compares, which cannot fail for a leaking experiment script. Nothing tests the rebuilt NetFlow/quantum splits or pool overlap (I checked those by hand: v3 clean).
3.8 **Hardware (low).** Internally consistent: 400 circuits x 1000 shots, ibm_kingston, 125 s usage. Noisy-simulator error 0.077 is 3x hardware 0.027, so the noise model is pessimistic; paper reports both.
3.9 **Overclaim check (medium).** The abstract's "consistent AUC edge" (0.0004-0.0037) is direction-only; Holm verdicts differ between 30-seed halves for 3/16 in-domain comparisons (paper.tex:317). Fine if "consistent" is read as direction.
Checked and fine: v3 samples (47 features, 0 duplicate vectors, 0 conflicts, 0 pool overlap); ToN dedup counts; Holm formula; UNSW partition macros (99,738 / 73,791 / 48.4% / 51.9%); hardware shots.

## 4. Stages that failed or could not run
Not run at all: smoke test, run_all (C), D, E. Reran only c_transfer, c_calib, c_ton (all exit 0, outputs in scratch). The `nf2/` (new v2) samples are used only by benchmark/bcommon.py. First attempt of the reruns failed because /usr/bin/time is absent (my command, not the repo).

## 5. Environment
python 3.13.18; Linux-6.18.44 x86_64 glibc 2.39; 2 CPUs; numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1, xgboost 3.4.1, torch 2.15.0, pennylane 0.45.1, qiskit 2.6.3, qiskit-aer 0.18.4, qiskit-ibm-runtime 0.52.1, matplotlib 3.11.2, pytest 9.1.1. pytest: 18 passed in 68.6 s. All 15 data files match their manifest hashes.

## 6. Could not check
Full numbers of the rerun, verifier exit code, Python 3.11 original pipeline, the qadv scripts needing unreleased data, two Holm p-values by hand, five abstract numbers traced to files, seed-change and label-shuffle experiments, and the cause of the first-run UNSW difference.

---
## Addendum: re-review of upstream main 344396d (was d7d707d)
Changed upstream: paper.tex (12 lines), REPRODUCE.md/README/RUN_ON_MAC wording, paper/PRESENTATION_PREP.md, a Kaggle notebook heading, and a new `reproduction/replication_runs/` folder (12 zip bundles + SHA256SUMS). **No .py, .sh, .json or .csv changed**, so every code, data and rerun finding above stands unchanged; the three stage reruns need no repeat.

| Earlier finding | Status at 344396d |
|---|---|
| #5 Contribution (iv) "two independent end-to-end runs are bit-identical" (paper.tex:32) | **Fixed in wording**: now "two end-to-end runs on one platform are identical; results that differ on a second platform are reported in the Reproducibility section". "every number is machine-generated" is still claimed while the rr* numbers are hand-typed (3.2). |
| #4 Abstract attributes -1.38 to "a second platform" | **Still open** (abstract unchanged). |
| 3.4 t-interval text vs percentile bootstrap in code | **Still open** (paper.tex:60 unchanged). |
| Items 2, 3, 6, 8; 3.3, 3.5-3.7 | Unchanged / open. |
Other upstream text edits (Sciammarelli description, "equal search budgets where tuned", "probably because the validation set shares the training distribution", "the hybrid and MLP recipes differ", geometric-difference sentence softened) are softer wording; I checked them against the cited code (fixed recipes in primary protocol, equal tuning budgets) and found no new problem. I did not verify the Sciammarelli quote (160 train / 40 test) against the paper itself.

New evidence checked: all 12 bundles pass `sha256sum -c`. Extracted the two original-pipeline bundles (no unsafe paths):
- upload1: hybrid 83.38 vs MLP 84.76, gap **-1.38**, seeds -3.19..-0.15, below MLP in 5/5 -> equals rrFirstGap/Hqnn/Mlp/Lo/Hi.
- upload2: hybrid 84.11 vs 84.09, gap **+0.01**, -2.48..+1.55, 2/5 negative -> equals the committed primary results.
So the sign flip is real and the hand-typed first-run macros are correct; the README's "which run is which" is answerable from these numbers (upload1 = first run, upload2 = rerun).
- File comparison upload1 vs upload2: 89 csv/json files compared (paper 88), 51 identical (paper 51), 6 within 1e-3 (paper 6), 32 larger (paper 31); structural differences by my definition 1 (paper 7). Counts agree within one file; the "7 in structure" is not reproduced by my definition (the paper may count the run manifest and the 3 extra logs).
Not checked from bundles: second-platform, 60-seed, qadv, Mac bundles (rr* numbers 126/41, seed-replication counts).

---
## Addendum 2: adversarial checks (E), smoke test, final status

**Verdict update.** Verifier exit code: **not obtained**. The full `run_all.py` chain (~864 min) was started but killed by the sandbox while idle, after the first classical stage started and before any stage finished, so `verify_reproduction.py` was not run (it must not run before the rerun). I cannot give a "reproduced / 3 differ / 1 not reproduced" verdict from a full rerun. What I did verify directly: the three flagged files reproduce **bit-exactly** at HEAD (max diff 0.0 over 180/210/85 rows) and the Dec-8 first-run files differ in exactly 37/180, 93/210, 8/85 rows by >0.01, matching the paper's rrUnr* counts. Cause (UNSW-trained rows only; same frame size 152,825, same attack rate) not proven; row-order change shifts 35/180 rows but does not recreate the first run.

**E1, unseen seeds 100-102, NF_UNSW (AUC):** XGB 0.9973/0.9970/0.9973 is best on all three. hybrid 0.9961/0.9960/0.9956; classical layer 0.9961/0.9953/0.9960; bypass 0.9898/0.9937/0.9940; MLP 0.9865/0.9932/0.9910. Hybrid beats bypass on 2/3 seeds and loses by 0.0003 on seed 102; hybrid-vs-classical is a tie within 0.001. No quantum advantage; consistent with the paper's conclusion.
**E2, shuffled training labels (NF_UNSW, seed 0):** hybrid AUC 0.498 / bal-acc 0.500 (chance, pass). bypass 0.609, classical layer 0.347, XGB 0.433: single-seed deviations from 0.5 of up to 0.15, so a one-seed shuffle cannot bound leakage tightly; no evidence of leakage in the hybrid path. Test set for these is the unshuffled held-out split (confirm in chk/adv.py).
**E3 duplicates, E4 Holm by hand, E5 abstract numbers:** see sections above and Addendum; all reproduced (E4: 20/20 p and p_holm to 6 decimals; E5: all five traced).
**E-extra logic review (this turn, grep-level, not line-by-line):** in run_kernel.py, run_pipeline.py, netflow_cross.py, netflow_directions.py, run_invariant3.py the scaler/PCA/mean-sd are fit on the training index only, and model selection uses a separate validation split; no test-set fit found. Not read in full: run_sweep.py, run_noise.py, run_novel*.py, hybrid.py, stats_*.py, run_gap3.py, src/ files, run_all.py.

**Smoke test (`reproduction/smoke_test.py`, 90 s per stage, wiring only):** exit status pending at time of writing; so far env, data_check, tests (49 s), sim_check (6 s), c_dir_unsup, c_dir_artifact, c_transfer, c_calib finished; c_pipeline, c_tune, c_dir_thresh, c_dir_extra, c_dir_seeds, c_ton, c_netflow, c_netflow_dir, b_e1 "started" (= past imports/paths/args). No FAILED so far. The smoke test restores tracked results with git checkout after every stage; repo tree clean at last check.

**Per-stage table (37 stages in run_all.py --list):** reproduced bit-exactly (reruns): c_transfer, c_calib, c_ton. Passed (tests): `tests`, `sim_check` via smoke. Wiring OK only (smoke, no result check): stages listed above. **Could not run (needs full ~10 h rerun not completed):** all other stages, including o_reproduce (needs python3.11 ./reproduce.sh, ~240 min), q_*, hardware_local, p_numbers, p_pdf. **Could not run (missing input, cannot be obtained here):** qadv item5_drift (CIC2018 sample), item5_cic2017_* and item6_* (private per-day CIC-IDS2017), handshake_sizes (OpenSSL 3.5), check_real_trace (pcap), qkd_real (QBER data), CIC-PQC_OAV, IBM hardware (not run by rule). `run_qadv_extra.py --fresh` not run.

**Wall-clock:** environment setup + pytest ~1.5 min; three classical reruns ~1 h each in background; adversarial script ~2 h; full chain not completed.
