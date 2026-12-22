# The three first-run files that the pinned code does not reproduce

Files: `classical/calib/calibration_all.csv`, `classical/ton/ton_cross_all.csv`, `classical/transfer/transfer_fix_all.csv`.
The first-run versions are in git history (commits f4cd940, 4681c95, e16a069). `main` holds the regenerated values, which a Mac run and a second-platform run both reproduce (see the paper's Reproducibility section).

## What the comparison shows (first-run file vs the regenerated file, all rows matched by key)

| File | Rows | Rows differing by more than 0.01 | Median difference |
|---|---|---|---|
| calibration_all.csv | 210 | 31 (AUC), 78 (recall) | 0.0002 (AUC), 0.0013 (recall) |
| ton_cross_all.csv | 85 | 6 to 7 per metric | 0.0000 |
| transfer_fix_all.csv | 180 | 28 (AUC), 29 (balanced accuracy) | 0.0000 |

- Most rows agree to four decimals. The differences are concentrated, not spread evenly.
- They concentrate where the model is trained on UNSW-NB15: source UNSW in 48 of 70 calibration rows (CIC 19 of 70, TON 18 of 70); 26 of 56 transfer rows (CIC 4 of 56, TON 3 of 56); and in `ton_cross_all.csv` only the two experiments that train on UNSW (X_UNSW_to_CIC and X_UNSW_to_TON, 4 of 6 rows each).
- They are not limited to one library: random forest, XGBoost and logistic regression rows all differ.
- Seeds 0 and 1 are affected in the transfer and ToN files, and seeds 0 to 4 in the calibration file.

## What this rules in and out

- [Likely] A general run-to-run nondeterminism or a single library upgrade would move rows of every source dataset, not mostly UNSW-trained rows. This pattern points at the UNSW input or its preprocessing at the time of the first run.
- [Certain] The code is not the difference: each of the three scripts has a single commit, and the rerun used that same script.
- [Certain] The UNSW raw files used by the reruns are hash-checked (`reproduction/data_manifest.json`). The testing file in the project (`UNSW_NB15_testing-set.csv`, sha256 starting 734fe6642edf758f) is identical to the one used by the reruns.
- [Certain] A second upload of `UNSW_NB15_testing-set.csv` (provided 2026-12-22) is byte-identical to the file the reruns used (15,380,800 bytes, sha256 starting 734fe6642edf758f). The testing file is not the difference.
- [Certain] The two training "parts" are in-order halves of the official training set: ids 1 to 87,670 and 87,671 to 175,341, contiguous, 175,341 rows in total. Concatenating them reproduces the official file's row order, so file splitting cannot change the seeded splits.
- [Likely] So the UNSW input files are ruled out, as far as the files we hold go. What remains is a difference in the environment or preprocessing that touches UNSW-trained models more than others (library versions, or a code state that was never committed). The paper already reports that older XGBoost versions and the original pins did not reproduce the files.

## How to settle it

Only the machine and environment of the first run can settle it, and neither was recorded. The paper's wording (environment not recorded) is therefore complete, and the table values in the paper come from the regenerated, reproducible files.
