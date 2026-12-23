# Fresh-account audit (tasks A and B): findings and what was done

Source: `AUDIT_REPORT_A_B.md` from an independent Claude session (interim, HEAD d7d707d with an addendum for 344396d). Each finding was checked against the repo before acting.

| # | Finding | Checked | Action |
|---|---|---|---|
| 1 | Test count 17 vs 18 | Yes | REPRODUCE.md says 18 |
| 2, 3, 3.5 | Dedup hashes 42 columns, models use 39 numeric ones | Yes: 571 duplicates on 42 columns, 656 on the 39; 124 of 73,791 test flows (0.17%) have a numeric twin in the pool | New `scripts/dedup_space_check.py` and `results/dedup_space_check.json`; new macros; Duplicate-removal paragraph states both spaces. Flows are kept, not removed |
| 4 | Abstract attributed -1.38 to a second platform | Yes: -1.38 is the first run (environment not recorded) | Abstract fixed |
| 5 | "bit-identical" runs | Already reworded in 344396d | none |
| 6 | "every other model below 67 per cent" (RandomForest 0.6705) | Yes | "about 67 per cent or lower" |
| 7, 3.1 | The three "unreproducible" files | Yes: the first-run versions differ; the versions in the repo are regenerated | Paper wording says so; analysis in `reproduction/UNREPRODUCED_FILES.md` |
| 8 | Legacy v2 samples "deduplicated", 4.8% and 1.9% of rows still share a feature vector | Yes: NF-UNSW 1,836 rows (4.79%), NF-CIC18 2,095 (1.90%), ToN-IoT 0; no label conflicts. In the quantum stages' stratified splits 4.1% (NF-UNSW) and 0.4% (NF-CIC18) of test flows have a feature twin in the training sample (`scripts/v2_sample_dup_check.py`, `results/v2_sample_dup_check.json`). The attack-family stages (`run_novel*.py`) already deduplicate on features | Paper: "deduplicated" qualified to whole-row, new Threats paragraph with the counts. Sensitivity run `quantum/run_ablation_featdedup.py` (stage `q_featdedup`, 5 seeds, in-domain, features-only dedup): every mean AUC falls by at most 0.0035, XGBoost stays ahead of the full hybrid on 10 of 10 seed-dataset pairs, full-minus-bypassed edge +0.0027 to +0.0018 (NF-UNSW) and +0.0002 to +0.0001 (NF-CIC18). Conclusions unchanged; absolute in-domain figures slightly optimistic |
| 3.2 | `rr*` numbers and the rerun table are hand-typed | Yes | Paper, README and REPRODUCE.md now say so |
| 3.3 | Test only catches decimals and "N of M" | Yes | Open (typed integers such as "890 parameters" remain possible) |
| 3.4 | Paper describes a t-interval, quantum-stage code uses a percentile bootstrap | Yes (`quantum/stats_generic.py`) | Methods paragraph describes both and notes the bootstrap is anti-conservative at five seeds |
| 3.6 | Few-label stages standardise the target with whole-target statistics | Yes (comment in `quantum/run_fewlabel.py`) | Threats paragraph added |
| 3.7 | Leakage tests cover only the original 5,000-flow pipeline | Yes | Open |
| 3.9 | "consistent AUC edge" is direction-only | Yes | Wording already says direction |

## Second part of the audit (auditor ran out of credits)

The auditor's second addendum (adversarial checks, smoke test) reached us after its credits ran out. What it did and did not establish:

- **Not obtained:** the full `run_all.py` rerun (killed by the sandbox after the first classical stage started) and the exit code of `verify_reproduction.py`. No "reproduced / n differ" verdict from a full rerun exists from this auditor. Also not run: the `qadv` stages that need unreleased data, `o_reproduce` (needs Python 3.11), hardware.
- **Reproduced by the auditor:** the three flagged classical files at HEAD are bit-identical to the committed ones (max difference 0.0 over 180, 210 and 85 rows); the first-run versions differ in 37/180, 93/210 and 8/85 rows by more than 0.01, matching the paper's counts. Holm p-values: 20 of 20 reproduced by hand to six decimals. Five abstract numbers were traced to files.
- **Unseen seeds 100-102 on NF-UNSW (reported by the auditor, not rerun here, not in the paper):** XGBoost is best on all three seeds (AUC 0.9970-0.9973); full hybrid 0.9956-0.9961; classical layer tied with the hybrid within 0.001; hybrid ahead of the bypassed circuit on 2 of 3 seeds. Consistent with the paper's conclusion.
- **Shuffled training labels (one seed, reported by the auditor):** hybrid AUC 0.498 (chance), but single-seed values for the controls range from 0.35 to 0.61, so one shuffled seed cannot bound leakage tightly. No evidence of leakage in the hybrid path. Whether the evaluation set was left unshuffled in the auditor's script was not confirmed.
- **Smoke test (wiring only):** no stage had failed when the credits ran out; its exit status was never reported.
- **Count differences against the paper's o_reproduce table:** the auditor compared 89 files (paper: 88), found 32 larger differences (paper: 31) and 1 structural difference (paper: 7). The paper's 7 includes the run manifest and extra logs, so this is a definition difference, not a disagreement about the data.

Still open for a second fresh-account pass: the full rerun, `verify_reproduction.py`, the second-platform, 60-seed, `qadv` and Mac bundles (the 126-number and seed-replication counts), and `o_reproduce` on Python 3.11.
