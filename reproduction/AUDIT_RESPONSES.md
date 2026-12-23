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
| 8 | Legacy v2 samples "deduplicated", 4.8% and 1.9% of rows still share a feature vector | Not verified here | Open |
| 3.2 | `rr*` numbers and the rerun table are hand-typed | Yes | Paper, README and REPRODUCE.md now say so |
| 3.3 | Test only catches decimals and "N of M" | Yes | Open (typed integers such as "890 parameters" remain possible) |
| 3.4 | Paper describes a t-interval, quantum-stage code uses a percentile bootstrap | Yes (`quantum/stats_generic.py`) | Methods paragraph describes both and notes the bootstrap is anti-conservative at five seeds |
| 3.6 | Few-label stages standardise the target with whole-target statistics | Yes (comment in `quantum/run_fewlabel.py`) | Threats paragraph added |
| 3.7 | Leakage tests cover only the original 5,000-flow pipeline | Yes | Open |
| 3.9 | "consistent AUC edge" is direction-only | Yes | Wording already says direction |
