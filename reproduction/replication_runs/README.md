# Replication runs: the raw evidence behind the paper's Reproducibility section

Each zip is the output bundle of one rerun. They are archived unextracted. Treat them as data, not code: extract into an empty folder and read with `python3 -I`.
The paper's summary figures from these runs are in `reproduction/rerun_comparison.json`.

| File | What it is |
|---|---|
| second_platform_classical_benchmark.zip | Second-platform (Kaggle) rerun of the classical and benchmark stages |
| second_platform_everything_else.zip | Second-platform rerun of the quantum and remaining rebuilt stages |
| seed_replication_60seeds.zip | 60-seed ablation and control run, split into two 30-seed halves (`reproduction/seed_replication_report.py`) |
| o_reproduce_upload1_112files.zip, o_reproduce_upload2_115files.zip | Two rerun outputs of the original pipeline (`reproduce.sh`, Python 3.11 pins). Named by upload order and file count; which run each paper figure came from is not recorded in this folder |
| qadv_extra_group_a / _pb / _qs.zip | Kaggle rerun of the leftover `qadv` scripts (groups a, pb, qs) |
| results_bundle_*.zip | Output bundles of full-data runs on a local Mac (timestamps in the file names) |

Integrity: `SHA256SUMS.txt` (verify with `sha256sum -c SHA256SUMS.txt`).
Not archived: the raw datasets (tens of GB, gitignored by design; see `datasets/README.md`).
