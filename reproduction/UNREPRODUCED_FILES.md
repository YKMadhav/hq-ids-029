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
- [Guessing] The first run used a different version of a UNSW file. The project holds two uploads of `UNSW_NB15_testing-set.csv` (one stored under an id-suffixed name), and only the newer is readable by name from a session. The older upload could be tested if it is uploaded under its own name.

## How to settle it

1. Upload the older testing-set file under a distinct name and compare its sha256 with `734fe6642edf758f…`. If it differs, run `classical/ton_cross.py` with it and see whether the first-run ToN rows reappear. That one script takes about 10 minutes.
2. If the hashes match, the first run's UNSW preprocessing differs and the cause stays unknown. The paper's wording (environment not recorded) is then correct and complete.
