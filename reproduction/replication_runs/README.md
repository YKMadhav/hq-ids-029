# Replication runs: the raw evidence behind the paper's Reproducibility section

Each zip is the output bundle of one rerun. They are archived unextracted. Treat them as data, not code: extract into an empty folder and read with `python3 -I`.
The paper's summary figures from these runs are in `reproduction/rerun_comparison.json`.

| File | What it is |
|---|---|
| second_platform_classical_benchmark.zip | Second-platform (Kaggle) rerun of the classical and benchmark stages |
| second_platform_everything_else.zip | Second-platform rerun of the quantum and remaining rebuilt stages |
| seed_replication_60seeds.zip | 60-seed ablation and control run, split into two 30-seed halves (`reproduction/seed_replication_report.py`) |
| o_reproduce_paper_source_115files.zip | The rerun of the original pipeline (`reproduce.sh`, Python 3.11 pins) that the paper cites. Its own `verification.json` gives 51 identical, 6 within 1e-3, 24 above 1e-3 and 7 structure differences over 88 files, matching the paper's counts |
| o_reproduce_earlier_run_reused_outputs_112files.zip | An earlier rerun of the same pipeline, not cited. Its own verification gives 80 of 88 files identical and its `RUN_MANIFEST.json` is byte-identical to the first run's, which suggests it reused existing outputs instead of regenerating them (the resume trap that `--fresh` later fixed). Kept for completeness, not as evidence of reproduction |
| qadv_extra_group_a / _pb / _qs.zip | Kaggle rerun of the leftover `qadv` scripts (groups a, pb, qs) |
| results_bundle_*.zip | Output bundles of full-data runs on a local Mac (timestamps in the file names) |

Integrity: `SHA256SUMS.txt` (verify with `sha256sum -c SHA256SUMS.txt`).
Not archived: the raw datasets (tens of GB, gitignored by design; see `datasets/README.md`).
