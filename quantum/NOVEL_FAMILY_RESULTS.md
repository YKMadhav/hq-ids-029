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

---
# Follow-up: shortcut-screened leave-one-family-out (5 seeds)
Script: quantum/run_novel2.py; data: quantum/results/novel_screened.csv, novel_screened_stats.csv (same stats script).
Change vs the first run: for every (dataset, family, seed), features whose single-feature AUC (benign vs the OTHER attack families, training data only) is >= 0.95 are dropped for all models; the held-out family never informs the screen. 5 seeds instead of 3.

## What the screen removed
Features kept: NF-UNSW 36 of 39, NF-CIC18 37-38, NF-TON 39 (nothing reached 0.95).

## Results (mean over 23 families)
| k | AUC xgb | AUC full | AUC classical | TPR@5%FPR xgb | full | classical |
|---|---|---|---|---|---|---|
| 0 | .9505 | .9096 | .9123 | .881 | .734 | .736 |
| 5 | .9567 | .9277 | .9239 | .891 | .781 | .769 |
| 20 | .9644 | .9400 | .9349 | .903 | .799 | .774 |
| 50 | .9697 | .9457 | .9422 | .916 | .816 | .800 |

- XGBoost vs Full: AUC +0.024 to +0.041 (Holm p <= 0.0005), TPR@5%FPR +0.10 to +0.15 (Holm p <= 0.0074). Larger than before.
- Full vs parameter-matched classical: AUC -0.003 (k=0), +0.004, +0.005, +0.004 (k=5/20/50); only k=20 passes Holm (p = 0.037). TPR differences +0.012 to +0.025, none significant after Holm.

## Reading
- The screen did not remove the artifact. UNSW families stay at 0.95-0.99 zero-shot with TTL features dropped, so the testbed signature is spread over several correlated features, not one. Single-feature screening is not a valid fix; a fair novelty test needs a different source network, not feature deletion.
- Genuinely hard cases are unchanged: NF-TON scanning (.66-.67 for all models), NF-TON mitm and ddos (XGB .90/.97 vs hybrids .71/.75), CIC18 Infilteration (~0.49, chance).
- Across all four quantum experiments the hybrid sits about +0.004 AUC above the parameter-matched classical layer, usually with a confidence interval that touches zero. If real it is far below any practical threshold and far below XGBoost; I do not claim it as an advantage.
