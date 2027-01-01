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
| independent_rerun_linux_audit_claude.zip | Independent rerun of the rebuilt and original pipelines by a fourth auditor (a separate Claude account) on 2-CPU x86-64 Linux, commit 344396d, from the former branch `audit-claude-otheracc` (reports, verifier output, adversarial checks; no result files). It reproduces the first run's headline numbers. |
| first_run_generated_numbers.tex | The paper macros of the first run, extracted from git commit 7cec6ad; read by the platform table. |
| rerun_table_before.tex, rerun_table_after.tex | The paper macros before and after the second-platform results were merged (commits 0e23a4b^ and 0e23a4b); the table of rerun outcomes in the paper is computed from these two files. |
| third_platform_mac_audit_vibe.zip | Independent rerun on a Mac by a second auditor (Mistral Vibe), taken from the former branch `audit-vibe` (300 files: logs, verifier output, regenerated results). The auditor's macOS user name in file paths was replaced by `<HOME>`, `<CLONE>` and `<AUDIT_CLONE>`; nothing else was edited. It was run on an earlier commit (3a28b78), before the duplicate fixes. |
| fourth_platform_arm64_audit_gemini.zip | Independent arm64 macOS rerun of 37 rebuilt-pipeline stages on commit 10e2b8e by a third auditor (Gemini), taken from the former branch `audit-gemini` (77 files: `AUDIT_GEMINI_REPORT.md`, `audit_gemini_logs/`, regenerated results). Verifier: 402 of 467 macros identical, 13 last-digit, 52 different. No path scrubbing was needed. |

Integrity: `SHA256SUMS.txt` (verify with `sha256sum -c SHA256SUMS.txt`).
Not archived: the raw datasets (tens of GB, gitignored by design; see `datasets/README.md`).
