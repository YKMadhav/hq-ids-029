# Direction 4: few-shot detection of a novel attack family (leave-one-family-out)
Script: quantum/run_novel.py; stats: quantum/stats_novel.py; data: quantum/results/novel_family.csv, novel_stats.csv.

## Design
- 3 NetFlow-v2 samples (NF-UNSW-NB15, NF-ToN-IoT, NF-CSE-CIC-IDS2018), 39 shared features, deduplicated, label conflicts removed.
- 23 (dataset, family) pairs with >=250 flows. For each pair the family is removed from training completely.
- k labelled flows of the held-out family (k = 0, 5, 20, 50; each shot weighted x10, same for every model) are added to a training set of 8,000 flows (benign + other attack families).
- Test: held-out half of the family vs held-out benign flows. Threshold for TPR@5%FPR comes from a separate benign validation split.
- Models: XGBoost; Full 4-qubit hybrid (12 circuit parameters); parameter-matched classical layer. 3 seeds; seed means give one value per family; paired Wilcoxon over the 23 families, bootstrap CI, Holm correction within each metric (12 tests).

## Results (mean over 23 families)
| k | AUC xgb | AUC full | AUC classical | TPR@5%FPR xgb | full | classical |
|---|---|---|---|---|---|---|
| 0 | .9515 | .9180 | .9152 | .884 | .766 | .768 |
| 5 | .9557 | .9291 | .9254 | .890 | .782 | .781 |
| 20 | .9640 | .9395 | .9344 | .901 | .799 | .783 |
| 50 | .9701 | .9460 | .9437 | .916 | .819 | .815 |

- XGBoost beats the Full hybrid at every k: AUC +0.024 to +0.034, Holm p <= 0.0056. TPR@5%FPR +0.10 to +0.12 (Holm p <= 0.062; significant at k = 0, 5, 50).
- Full vs parameter-matched classical: AUC difference +0.002 to +0.005; one Holm-significant result (k = 20, +0.0051, p = 0.024), not significant at k = 0, 5 and (after correction) 50. TPR difference is within noise (|diff| <= 0.016, CIs include 0).
- Few-shot helps all models a little (mean AUC gain 0 -> 50 shots: classical +0.029, full +0.028, xgb +0.019).

## The headline is inflated by testbed artifacts (checked)
Best single-feature AUC, benign vs each family: NF-UNSW families 0.974-0.989 (MIN_TTL / MAX_TTL); NF-CIC18 families mostly 0.92-1.00 (DURATION_IN, TCP_WIN_MAX_IN, IN_PKTS, L7_PROTO). A "novel" family that one raw feature already separates is detected at 0.97+ zero-shot by any model, which says nothing about generalisation. Genuinely hard cases: NF-TON (scanning .64-.70, mitm .71-.88, ddos .70-.97) and CIC18 Infilteration (~0.47-0.49, chance level; best single feature 0.57).
Where the hybrids lose most is also where the problem is hard: TON ddos, XGB 0.970 vs Full 0.748 and classical 0.702.

## Caveats
- Noiseless simulation, 8 epochs, no tuning of the hybrids, one 4-qubit architecture; training set capped at 8,000 flows.
- Only 3 seeds; families treated as independent units although they share datasets and a benign pool.
- NetFlow samples, not full data. Families under 250 flows excluded. Shot weight x10 chosen once, not tuned.
- Dataset-level (not just family-level) artifacts mean zero-shot numbers on UNSW and CIC18 should not be quoted as generalisation.

## Conclusion
No evidence that the quantum layer helps novel-family detection. It matches a parameter-matched classical layer (differences <= 0.005 AUC) and is clearly worse than XGBoost (about 0.02-0.03 AUC, about 0.10 TPR at 5% FPR).
