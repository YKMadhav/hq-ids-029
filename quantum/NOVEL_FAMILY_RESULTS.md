# Direction 4: few-shot detection of a novel attack family (leave-one-family-out)
Script: quantum/run_novel.py; stats: quantum/stats_novel.py; data: quantum/results/novel_family.csv, novel_stats.csv.

All inputs are standardised with the mean and standard deviation of the base training rows. An earlier version of both scripts passed unscaled log inputs to the two neural models; the numbers below replace those.

## Design
- 3 NetFlow-v2 samples (NF-UNSW-NB15, NF-ToN-IoT, NF-CSE-CIC-IDS2018), 39 shared features, deduplicated, label conflicts removed.
- 23 (dataset, family) pairs with >=250 flows. For each pair the family is removed from training completely.
- k labelled flows of the held-out family (k = 0, 5, 20, 50; each shot weighted x10, same for every model) are added to a training set of 8,000 flows (benign + other attack families).
- Test: held-out half of the family vs held-out benign flows. Threshold for TPR@5%FPR comes from a separate benign validation split.
- Models: XGBoost; Full 4-qubit hybrid (12 circuit parameters); parameter-matched classical layer. 3 seeds; seed means give one value per family; paired Wilcoxon over the 23 families, bootstrap CI, Holm correction within each metric (12 tests).

## Results (mean over 23 families)
| k | AUC xgb | AUC full | AUC classical | TPR@5%FPR xgb | full | classical |
|---|---|---|---|---|---|---|
| 0 | .9512 | .9206 | .9248 | .883 | .765 | .767 |
| 5 | .9556 | .9337 | .9366 | .889 | .805 | .798 |
| 20 | .9640 | .9444 | .9426 | .902 | .816 | .819 |
| 50 | .9702 | .9529 | .9485 | .916 | .829 | .825 |

- XGBoost beats the Full hybrid at every k: AUC +0.017 to +0.031, Holm p <= 0.012. TPR@5%FPR +0.08 to +0.12, but none of these passes Holm (p >= 0.065).
- Full vs parameter-matched classical: AUC -0.004 (k=0), -0.003 (k=5), +0.002 (k=20), +0.004 (k=50). Only k=50 passes Holm (p = 0.017). No TPR difference is significant.
- Few-shot helps all models a little (mean AUC gain 0 -> 50 shots: classical +0.024, full +0.032, xgb +0.019).

## The headline is inflated by testbed artifacts (checked)
Best single-feature AUC, benign vs each family: NF-UNSW families 0.974-0.989 (MIN_TTL / MAX_TTL); NF-CIC18 families mostly 0.92-1.00 (DURATION_IN, TCP_WIN_MAX_IN, IN_PKTS, L7_PROTO). A "novel" family that one raw feature already separates is detected at 0.97+ zero-shot by any model, which says nothing about generalisation. Genuinely hard cases: NF-TON (scanning .64-.70, mitm .71-.88, ddos .70-.97) and CIC18 Infilteration (~0.47-0.49, chance level; best single feature 0.57).
Where the hybrids lose most is also where the problem is hard: TON ddos, XGB 0.969 vs Full 0.760 and classical 0.783.

## Caveats
- Noiseless simulation, 8 epochs, no tuning of the hybrids, one 4-qubit architecture; training set capped at 8,000 flows.
- Only 3 seeds; families treated as independent units although they share datasets and a benign pool.
- NetFlow samples, not full data. Families under 250 flows excluded. Shot weight x10 chosen once, not tuned.
- Dataset-level (not just family-level) artifacts mean zero-shot numbers on UNSW and CIC18 should not be quoted as generalisation.

## Conclusion
No practically relevant evidence that the quantum layer helps novel-family detection. It matches a parameter-matched classical layer (differences <= 0.005 AUC) and is worse than XGBoost (about 0.02-0.03 AUC; the TPR gap of about 0.10 is not significant after correction).

---
# Follow-up: shortcut-screened leave-one-family-out (5 seeds)
Script: quantum/run_novel2.py; data: quantum/results/novel_screened.csv, novel_screened_stats.csv (same stats script).
Change vs the first run: for every (dataset, family, seed), features whose single-feature AUC (benign vs the OTHER attack families, training data only) is >= 0.95 are dropped for all models; the held-out family never informs the screen. 5 seeds instead of 3.

## What the screen removed
Features kept: NF-UNSW 36 of 39, NF-CIC18 37-38, NF-TON 39 (nothing reached 0.95).

## Results (mean over 23 families)
| k | AUC xgb | AUC full | AUC classical | TPR@5%FPR xgb | full | classical |
|---|---|---|---|---|---|---|
| 0 | .9504 | .9161 | .9175 | .880 | .765 | .765 |
| 5 | .9566 | .9339 | .9345 | .890 | .806 | .797 |
| 20 | .9645 | .9450 | .9437 | .903 | .819 | .820 |
| 50 | .9698 | .9545 | .9489 | .916 | .837 | .817 |

- XGBoost vs Full: AUC +0.015 to +0.034 (Holm p <= 0.0097), TPR@5%FPR +0.08 to +0.11 (Holm p <= 0.022).
- Full vs parameter-matched classical: AUC -0.001 (k=0), -0.001 (k=5), +0.001 (k=20), +0.006 (k=50); only k=50 passes Holm (p = 0.007), also for TPR (+0.020, p = 0.016).

## Reading
- The screen did not remove the artifact. UNSW families stay at 0.93-0.99 zero-shot with TTL features dropped, so the testbed signature is spread over several correlated features, not one. Single-feature screening is not a valid fix; a fair novelty test needs a different source network, not feature deletion.
- Genuinely hard cases are unchanged: NF-TON scanning (.62-.66 for all models), NF-TON mitm and ddos (XGB .90/.97 vs the neural models .77-.81/.77-.79), CIC18 Infilteration (~0.48-0.49, chance).
- The sign of Full minus matched classical changes with the shot count. The one significant cell (k=50) is about +0.006 AUC, far below any practical threshold and far below XGBoost; I do not claim it as an advantage.
