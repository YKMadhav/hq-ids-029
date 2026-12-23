# Reproducing HQ-IDS-029 from scratch

> For the full rerun the data comes from `datasets/raw/` and one script, `run_everything.py`, does sections 2-5 below. See `RUN_ON_MAC.md`.

This guide is for someone who has never seen the repository: an independent auditor (a person or another AI) or the author on a new machine.
The goal is to regenerate every number in `paper/paper.tex` from the raw inputs and to find anything that does not match.

**Everything runs on a CPU. No GPU, no quantum hardware and no IBM account are needed.** The one exception to "regenerate everything" is the real IBM
hardware measurement (`quantum/hw_package/results/hardware_*.json`); it was taken once on `ibm_kingston` and cannot be re-run offline.

## 1. What is in the repository

| Part | Folders | Covers | Environment |
|---|---|---|---|
| **Original pipeline** | `src/`, `experiments/`, `qadv/`, `scripts/`, `tests/`, `reproduce.sh` | The audited UNSW-NB15 study: matched controls, official-split evaluation, the quantum-advantage search (`qadv/`), quantum-native inputs | Python **3.11**, `requirements.txt` |
| **Rebuilt pipeline** | `classical/`, `benchmark/`, `quantum/` | The from-scratch classical study, the four-source NetFlow benchmark, the matched-control quantum evaluation, the hardware package | Python 3.11-3.13, `reproduction/requirements-rebuilt.txt` |
| **Paper** | `paper/`, `scripts/generate_paper_numbers.py`, `scripts/scratch_numbers.py`, `scripts/scratch_numbers2.py` | `paper.tex` contains no typed result numbers: every number and table is generated from the result files, except the Reproducibility-section figures (`rr` macros and the rerun table), which come from `reproduction/rerun_comparison.json`, filled in by hand | any; TeX optional |
| **Reproduction tools** | `reproduction/` | data staging, one-command runner, smoke test, verifier | Python standard library + the pipeline's packages |
| Archive | `archive/` | Retired manuscripts and the claims withdrawn from them. **Not evidence.** | |

Other notes in the repository (`classical/*.md`, `benchmark/*.md`, `quantum/*.md`, `EXECUTION_LOG.md`, `PROJECT_FINAL_REPORT.md`, `SCIENTIFIC_STATUS.md`) are
working notes. Some quote numbers typed by hand that differ slightly from the generated ones. **The paper and the CSV/JSON result files are authoritative.**

## 2. Environment

```bash
git clone https://github.com/YKMadhav/hq-ids-029.git && cd hq-ids-029

# Rebuilt pipeline (classical/, benchmark/, quantum/), Python 3.11-3.13
python3 -m venv .venv-rebuilt && source .venv-rebuilt/bin/activate
pip install -r reproduction/requirements-rebuilt.txt
python3 reproduction/env_report.py          # writes reproduction/logs/env.json; keep it with your report
```

The committed results of the rebuilt pipeline were produced on Python 3.13.18, Linux x86-64, 2 CPU cores, with the versions in that file.
On another operating system, CPU (for example Apple silicon) or library version, tiny floating-point differences are expected. Section 6 says which differences are acceptable.

The original pipeline needs its own interpreter and pins (`pandas==2.0.3` has no wheels for Python 3.12+): `reproduce.sh` creates `.venv` from `requirements.txt` and refuses to run on anything but 3.11
(`PYTHON_BIN=/path/to/python3.11 ./reproduce.sh`). Keep the two environments separate.

## 3. Data

Raw data is **not** in git (size and licences). 15 input files are needed; `reproduction/data_manifest.json` lists each with its SHA-256, size, role and where it comes from.

```bash
python3 reproduction/stage_data.py --source ~/Downloads /path/to/other/folders   # finds each file BY HASH (names and prefixes do not matter), copies it to data_external/
python3 reproduction/stage_data.py --check                                       # verifies everything, changes nothing
```

`data_external/` (git-ignored) will contain `classical_raw/` (the official UNSW-NB15 training file split into the paper's two parts, and the test set, a CIC-IDS2017 sample, ToN_IoT `train_test_network.csv`),
`nf2_legacy/` (3 legacy NetFlow-v2 samples), `nf2/` (3 new v2 samples) and `nf3/` (4 NetFlow-v3 samples). Staging also builds `data/UNSW_NB15_training-set.csv`
(part 1 + part 2 without its header line) and `data/UNSW_NB15_testing-set.csv` for the original pipeline; their hashes equal the ones recorded in `results/RUN_MANIFEST.json`.

**What you must know about the inputs (read before trusting a rerun):**
1. The NetFlow samples are *frozen inputs*, not regenerated. They were cut from the full public NetFlow files on the author's machine (`data_prep/make_v3_samples.py` for the `nf2/` and `nf3/` samples).
   The first-generation sampler that made the three `nf2_legacy/` files was **not preserved**. Their SHA-256 values are the only identity they have. Regenerating samples from the full UQ files
   (https://staff.itee.uq.edu.au/marius/NIDS_datasets/) may give different rows; if you do that, expect differences everywhere downstream and say so.
2. The CIC-IDS2017 file is a 56,661-row sample, not the full data set. ToN_IoT and UNSW-NB15 are the standard releases.
3. The project that holds the author's files contains two uploads named `UNSW_NB15_testing-set.csv`. The manifest hash (`734fe664...`) is the one whose hash matches the original run manifest.
4. Per-source deduplication statistics of the NetFlow files are in `data/netflow_v2_reports/` and `data/netflow_v3_reports/`.

## 4. Running

```bash
python3 reproduction/smoke_test.py            # ~1 hour: starts every stage for 90 s each to catch import/path/argument errors; restores result files afterwards
python3 reproduction/run_all.py --list        # the stages, commands and rough minutes
python3 reproduction/run_all.py               # every stage; the rebuilt pipeline alone is about 10 hours on 2 cores, the original pipeline adds about 4 (estimates from the stage table, not measurements)
python3 reproduction/run_all.py --group classical      # or benchmark | quantum | hardware_local | paper | checks | original
```

Rules for a clean verification run:
* Use a **fresh clone** and **do not commit** until you have run the verifier (it compares against git `HEAD`).
* Run stages in the order listed. `q_control` needs `q_ablation`; `c_dir_*` need `c_tune`; `q_stats` needs all `q_*`; `p_numbers` needs everything.
* Every stage writes `reproduction/logs/<stage>.log`; `reproduction/logs/summary.json` records exit codes and times.
* Five quantum stages (`q_ablation`, `q_control`, `q_kernel`, `q_sweep`, `q_fewlabel`) are *resumable*: if their output CSV exists they skip every finished seed. A fresh clone ships those CSVs, so a naive run would regenerate nothing and the verifier would compare the committed files with themselves.
  `run_all.py` and `smoke_test.py` therefore **delete those five CSVs before the stage runs** (`--resume` turns this off; do not use it for verification). If you run any of those scripts by hand, delete its output CSV first.
* The first version of this package did not do that. It was found during the smoke test, so treat any earlier claim of a from-scratch quantum rerun with suspicion.
* Seeds are fixed in the scripts; the runner also sets `PYTHONHASHSEED=0` and two threads.
* `--quick` is for smoke tests only: it uses tiny seed counts and overwrites result files.

The original pipeline: `python3 reproduction/run_all.py --group original` (or `PYTHON_BIN=python3.11 ./reproduce.sh`; `REPRO_QUICK=1` skips the long experiments). It covers steps 1-15 of `reproduce.sh`.
**It does not cover** the other `qadv/` scripts, whose results the original forensic-paper sections also use. Neither `reproduce.sh` nor `run_all.py` runs them, so **this package does not verify those results**.
The grouping below comes from reading each script's header and imports. I did **not** run these scripts, so an auditor must confirm each line and report "could not run: missing X" instead of skipping it silently.
Run them as `PYTHONPATH=. python qadv/<script>.py <args>`; the pre-registration notes (`qadv/*_PREREGISTRATION.md`) and docstrings give the arguments.
* **Read only the UNSW files that staging already creates (should be runnable):** `item1_scale12.py`, `item2_mps_tuning.py`, `param_budget.py`, `param_budget_tuned.py`. `fuzzers_diagnostic.py` is probably in this group, but its docstring mentions a "5k sample" I could not trace.
* **Self-contained simulators, no data file (should be runnable):** `qkd_sim.py` and `qkd_eval.py` (simulated decoy-state telemetry) and `qubo_featsel.py`. Their pre-registration notes say how to call them.
* **Need inputs that are not supplied, so they cannot be re-run here:**
  * `item5_drift.py` needs `data/cic2018_sample.csv`, which `scripts/make_cic2018_sample.py` builds from the full CSE-CIC-IDS2018 files.
  * `item5_cic2017_days.py`, `item5_cic2017_grid.py`, `item5_cic2017_alarm_test.py`, `item5_cic2017_thursday.py` and `item6_cic2017_supervised_temporal.py` need a private per-day CIC-IDS2017 sample. The author's file is not in git; see `results/qadv/DATA_SOURCES.md`.
  * `handshake_sizes.py` needs an OpenSSL 3.5 binary with ML-KEM and ML-DSA.
  * `check_real_trace.py` needs a packet capture in `data/real_traces/`.
  * `qkd_real.py` reads the QBER data described in `qadv/QKD_REAL_PREREGISTRATION.md`.
* **`qadv/qstate/`** was not examined at all.

## 5. Checking the result

```bash
python3 reproduction/verify_reproduction.py
```

It compares every regenerated result file in `classical/*`, `benchmark/results`, `quantum/results` and `quantum/hw_package/results` with git `HEAD`, then compares all
paper macros in `paper/generated_numbers.tex` (about 380) and the 42 table files `paper/tab_*.tex`. Exit code 0 = every paper number reproduces at its printed precision and every
file is within 1e-3; 3 = paper numbers match but some raw files differ by more than 1e-3 (inspect them); 1 = not reproduced (structure or paper-number differences).
`reproduction/logs/verification.json` has the full list.

Then run `python3 -m pytest -q tests` (18 tests, including one that fails if `paper.tex` contains a typed decimal) and, if TeX is installed, `cd paper && latexmk -pdf paper.tex` (expect 0 undefined references).

## 6. How to read differences

* **Identical or <= 1e-9:** same platform and library behaviour.
* **<= 1e-6 or <= 1e-3:** normal across operating systems, CPU types and library versions (neural-network training and boosted trees are not bit-identical across platforms).
* **Last-digit differences in a macro:** rounding at the printed precision; report but do not treat as failure.
* **A macro that changes beyond its last digit, a changed ranking, a sign flip of a paired difference, or a changed Holm-corrected conclusion:** a real discrepancy. Report the file, the macro, both values and the platform.
* The statistics scripts (`quantum/stats_*.py`) are deterministic given their input CSV (`RandomState(0)`); on the committed CSVs they reproduce the committed statistics tables exactly.

## 7. Where an auditor should push hardest (known weak points)

1. **Frozen sample inputs** (section 3): results depend on the exact rows of the samples; the legacy sampler is lost.
2. **Duplicate and label-conflict handling** differs between the data-quality audits (`classical/`, UNSW official; `data/netflow_v3_reports/`, NetFlow v3). Check that the paper's audit table matches the reports.
3. **Hybrid models are lightly tuned** and trained for few epochs; the paper claims a negative result, so check whether any stage trains the hybrids unfairly against the classical controls (parameter counts are in the result CSVs).
4. **Few seeds** in several stages (5 seeds make exact-test p-values at best 0.0625; 3 seeds in the first novel-family run). Check that the text does not claim more than that.
5. **The 16 (family, target) pairs share four sources** and are not independent; intervals over pairs understate uncertainty.
6. **The paper's statistics:** Holm correction is applied within each comparison, not across the whole paper.
7. **Old notes versus generated numbers:** list any number in a `.md` note that disagrees with the paper and say which one is right.
8. **References:** `paper/paper.tex` bibliography. Some entries were confirmed only on library or listing pages; `results/REFERENCE_CHECK.md` records what was verified and what was not.
9. **Unsupervised or leakage claims:** check `tests/test_leakage.py` really tests what its name says (fitted scalers, split overlap, row identifiers).
10. **Hardware claim:** `quantum/hw_package/` reproduces the ideal and noisy-simulator numbers locally; the real-device numbers can only be checked for internal consistency (shots per circuit, job usage, score correlation).

## 8. Running the local macOS phase

On a MacBook: install Python 3.11 and 3.13 (for example with `brew install python@3.11 python@3.13`), create the two virtual environments of section 2, optionally install a TeX distribution (BasicTeX is enough, plus `adjustbox` and `booktabs` packages) and run section 4.
No code uses CUDA or Apple's MPS. Set nothing else. If `torch` or `xgboost` fails to import, install the CPU wheels. Expect the full run to take several hours; start with `smoke_test.py`.
Keep `reproduction/logs/` and the output of `verify_reproduction.py`; those are the evidence.
