> **Historical snapshot.** A review of the paper as it stood on 2026-12-20. Current numbers and their limits are in `paper/paper.tex`.

# Hostile read of paper/paper.tex, 2026-12-20 (claims against tables)
Status 2026-12-21: items 1-17 applied on branch paper-hostile-fixes. Two further findings from the NetFlow audit section were fixed in the same pass ("Novelty is not the cause" / "the failure is source shift" reworded as consistent-with). Not read: Related Work and Models sections. Item 13 is only partly done: counts in prose are macros and a test enforces it, but the counts table in Reproducibility is still typed.
Severity: A = a reviewer can show the sentence is false from our own files; B = overstated or inconsistent; C = wording.

| # | Where | Problem | Fix | Sev |
|---|---|---|---|---|
| 1 | Abstract; Reproducibility para 1 | "regenerates every number" / "every result file except the hardware job" is false: QKD, PQC, CIC temporal need data not among the inputs; 3 files do not reproduce | "regenerates every number from the released result files; see Reproducibility for what was independently rerun" | A |
| 2 | Discussion | "loses to gradient boosting on every test" is false. Full beats XGBoost in 4 of 10 ablation cells (all zero-shot, by 0.009 to 0.276 AUC, where XGBoost is near or below 0.5), 1 of 12 few-label cells, 15 of 92 novel-family cells | "loses on every in-domain test; in zero-shot transfer all models are near chance and the order is unstable" | A |
| 3 | Abstract vs Discussion | "removing an attack family changes nothing" vs "changes little" | use "changes little" | B |
| 4 | Abstract | "fail because of source shift" is causal; evidence is source identifiability (99.6%) | "consistent with source shift" | B |
| 5 | Abstract, ablation paragraph | "no robust gain" / "no significant difference" vs the 60-seed replication (Full beats the 12-parameter layer by 0.0004 to 0.0037 AUC in both halves) | state the small consistent edge and why it is not evidence of a quantum contribution | A |
| 6 | Discussion vs Sec. qni, Threats | Discussion says quantum-native inputs were "simulated sources only"; Sec. qni and Threats say the QKD background trace is real with injected attacks | state "real background trace, injected attacks" everywhere | B |
| 7 | Results, ablation | bypassed circuit scores 85.82 vs trained 84.11 (balanced acc 85.34 vs 83.54, MCC 0.736 vs 0.710, FPR 27.4 vs 31.6), but text says "within seed variability" with no paired test; the 30-split sample shows 0.07 | add a paired 5-seed test of bypass vs trained, or say the point estimate favours bypass | B |
| 8 | Results, primary | "AUC of the hybrid (0.970) equals the MLP's (0.967)" | "is within 0.003 of" | C |
| 9 | Results, importance | dttl, swin, ct_state_ttl "characterise the capture testbed rather than attack semantics" is asserted, not shown | "may reflect testbed properties" | B |
| 10 | Results, header proxy | all neural models give 78.58 +/- 0.00 over five seeds; "five seeds" adds nothing | say the five-field input is deterministic for these models | C |
| 11 | Results, zero-day | table has no seed count; quantum AE AUC 0.684 +/- 0.131 | add n to the caption | C |
| 12 | Threats | "fixed recipes without per-model tuning" contradicts Sec. classical "Model coverage and tuning" | "in the primary protocol" | B |
| 13 | Reproducibility | integer results typed in text (14 of 186, 10 of 186, 93 of 210, 8 of 85, 37 of 180, 29 of 68,721, 36 of 40, 20 of 24, 88/51/6/31/7); the repo test checks decimals only | move to macros, extend the test | B |
| 14 | Reproducibility | "the change comes from the platform and library builds" is an inference; the first run's environment was not recorded | "we attribute ... but cannot confirm" | B |
| 15 | Reproducibility | "XGBoost 2.1.4, 3.0.5 and the original pins did not reproduce them" has no log in the repo | commit the log or drop the sentence | B |
| 16 | Discussion | "of the order of other differences among classical heads" cites no table | cite a table or drop | B |
| 17 | Abstract | the cross-platform sign flip of the primary gap is only in Reproducibility; the abstract says "changes with the seed" | add "and with the platform" | B |
