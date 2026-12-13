# Claims withdrawn from the original draft (paper_draft.html / results/paper_draft.html)

Kept as an audit record. The live manuscript is `paper/paper.tex`; see `archive/stale_manuscripts/README.md`.

The earlier draft used 5,000 sampled UNSW-NB15 flows, five seeds, and a 30-seed ablation. This rewrite uses the audited data above. The forensic audit on branch `claude/forensic-additions` reports that the sampled flows contained exact duplicates, so the earlier accuracies were optimistic.

| Earlier claim | Status | Reason |
|---|---|---|
| Hybrid VQC has the lowest false-positive rate among neural models (14.67% against 16.80%) | Withdrawn | The gap to the Bypassed control (16.05%) is smaller than the seed spread (±3.6 to ±4.2 points), five seeds, no significance test; not reproduced under the audited protocol |
| +0.80% accuracy advantage at d = 4 | Withdrawn | One run per dimension on 1,000 test flows, no interval; the 30-seed test at d = 4 shows no difference (p = 0.63) |
| M3 readout mitigation recovers 46.6% of drift | Not reproduced | Not re-run here; noise of 0.03 readout error left AUC unchanged, and hardware expectation error was 0.027 without mitigation |
| p = 0.6266 "formally proves" the classical bottleneck dominates | Reworded | A non-significant test shows no detected difference, not equivalence; the intervals and matched controls are what support the conclusion |
| "First unified 7-model benchmark" | Removed | Cannot be verified |
| XGBoost 94.52% accuracy | Not reproduced | Sampled flows contained duplicates; audited XGBoost scores about 0.92 (random split) and 0.83 (official split) |
| Circuit "depth 9" in the pipeline figure | Corrected | The text and code use two repetitions (12 parameters) |
| Five QML-IDS references | Removed | Bibliographic details unverified |
