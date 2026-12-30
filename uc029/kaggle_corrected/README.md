# UC-029 Kaggle evaluation artifacts

This directory contains the corrected unattended evaluation notebook, focused
synthetic regression tests, and the explicitly supplied Kaggle run artifacts.
The run files are observations from run
`20261229T080412Z_16_712554`; they are exploratory and do not replace the
repository's CTU-13 results.

## Notebook provenance (corrected 2026-12-30)

An earlier commit stored a different notebook here: one that computed the
standardisation mean and spread on raw values but applied them to `log1p`
values, and that could not read IoT-23 files with a merged label header. The
notebook now stored is the patched one. The run artifacts come from the patched
run (all 23 IoT-23 files loaded and per-flow scores were written, neither of
which the earlier notebook does). The artifacts themselves carry no code hash,
so this attribution rests on that behaviour.

## Run summary

- Environment: Python 3.13.18, scikit-learn 1.6.1, NumPy 2.1.3, pandas 2.3.3,
  Linux x86_64, four logical CPUs; elapsed 3.45 hours.
- Seeds: 42, 43, 44. Each file was capped at 3,000,000 rows; the seeded
  uniform-priority sample retained at most 20,000 rows per group and binary
  class. The metadata flags possible truncation for 14 files (12 IoT-23, one
  CSE-CIC-IDS2018, one CIC IoT 2023). Reported counts are scanned-row counts,
  not full-dataset totals where capped.
- All 228 inventoried inputs have SHA-256 hashes. `results.csv` has 17,100
  rows: 15,750 scored and 1,350 marked `unscorable_no_attack_test_rows`.
  All 5,700 model-configuration budget rows are marked completed. The run's
  overall status is `completed_with_failures_or_skips` because CIC IoT has no
  valid wall-clock timestamp and chronological/delay evaluation was skipped.
- CIC IoT results are non-temporal family evaluation using its original
  train/validation/test files (33 attack families, 99 seed-by-family scored
  units). The other results are source-file-group holdouts, not verified
  independent capture or episode claims. No episode delay is available.
- The one-percent operating-point medians below use the supplied aggregate
  file. They summarize scored seed-by-group units, not a pooled estimate or
  confidence interval:

| Dataset and evaluation unit | Classical result shown | ZZ exact-simulator result | Interpretation |
|---|---|---|---|
| CSE-CIC-IDS2018, source-file holdout (10 groups; 30 scored seed × group units) | Laplacian: FPR 0.515%, recall 0.310% | FPR 0.614%, recall 0.205% | Recall remains very low at the nominal 1% FPR target. |
| DAPT 2020, source-file holdout (7 groups; 21 scored units; 9 additional no-attack units) | Laplacian: FPR 1.186%, recall 0% | FPR 1.082%, recall 0.058% | Recall is near zero; the dataset identity and terms remain unverified. |
| IoT-23, source-file holdout (20 groups; 60 scored units; 9 additional no-attack units) | Isolation Forest: FPR 0.379%, recall 0.0025% | FPR 0.112%, recall 0% | Recall is effectively zero at this operating point. |
| CIC IoT 2023, non-temporal family evaluation (33 families; 99 units) | Laplacian: FPR 0.963%, recall 40.111%; Isolation Forest recall 40.277% | FPR 0.968%, recall 24.377% | More promising family-only result; Laplacian recall exceeds ZZ in this run. It is not timeline or capture evidence. |

FPR and recall are shown as percentages. The aggregation first takes the
median across configurations within each seed × held-group unit, then the
median across those units. The three seeds share data and are not independent
dataset replications. No bootstrap interval or population-level guarantee is
included in these files.

## Provenance and claim limits

IoT-23 publisher metadata is verified from Zenodo record 4743746 (version
1.0.0, CC BY 4.0). CSE-CIC-IDS2018 and CIC IoT 2023 publisher license/version
details and all Kaggle mirror terms are marked unverified. DAPT 2020 identity,
publisher source, and terms remain unverified. The stored user data
acknowledgements do not verify permission or license.

The notebook is an exact classical simulation for its quantum-kernel arm. No
QPU/hardware advantage, SOC/operator validation, production suitability, or
attack-episode delay is claimed. The supplied legacy summary/run from the
earlier uncorrected notebook is invalidated and is not copied here as corrected
evidence.

## Files

- `uc029_all_datasets_corrected.ipynb` — unattended Kaggle notebook.
- `test_uc029_all_datasets_corrected.py` — synthetic tests; does not load
  Kaggle data.
- `run_artifacts/aggregate_results.csv`
- `run_artifacts/execution_journal.csv`
- `run_artifacts/files_found.json`
- `run_artifacts/group_counts.csv`
- `run_artifacts/inventory_sha256.csv`
- `run_artifacts/matched_quantum_classical_budget.csv`
- `run_artifacts/matched_quantum_classical_results.csv`
- `run_artifacts/results.csv`
- `run_artifacts/run_metadata.json`

The 506 MB `scores/*.npz` archive was not provided and is not included. No raw
dataset files are included.
