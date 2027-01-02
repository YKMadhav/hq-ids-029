# Classical-from-scratch baseline (branch `classical-from-scratch`)

> **Historical.** First classical baseline; the branch named above has since been merged. Current numbers are in `paper/paper.tex`.
Run: `python3 -I classical/run_pipeline.py DATA_DIR classical/results` (3 seeds; outputs `results_all.csv`, `results_summary.csv`, `data_audit.json`).

Data: full official UNSW-NB15 train (175,341) + test (82,332) pooled = 257,673 flows; CIC-IDS2017 subsample (56,661) for zero-shot only.
Cleaning: dropped id/proto/service/state/attack_cat (39 numeric features); removed 1,898 label-conflicting rows and 102,950 exact duplicates -> 152,825 unique flows (40% of the raw data was duplicate).
Leakage controls: stratified 70/10/20 split, asserted zero train/test feature-vector overlap, scaler fit on train only, label-shuffle control (AUC 0.502), single-feature AUC screen (max 0.82 for sttl).

| Protocol | stump | logreg | MLP | RF | XGB (acc / AUC) |
|---|---|---|---|---|---|
| A pooled dedup random | .812 | .870 | .906 | .918 | .919 / .981 |
| B official split, cross-dup removed | .679 | .763 | .818 | .821 | .830 / .968 |
| D aligned 12 feats in-domain | - | .726 | .878 | .893 | .899 / .972 |
| D zero-shot UNSW->CIC (AUC) | - | .663 | .697 | .422 | .411 |

Leave-one-family-out (XGB acc): Fuzzers .53, Analysis .75, others .94-.97.
Caveats: 3 seeds only; fixed hyperparameters (not tuned); CIC alignment is approximate (Argus vs CICFlowMeter semantics differ); CIC sample is a subset.
