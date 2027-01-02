# Run the whole study on your Mac, on the raw datasets

One command (`run_everything.py`) reruns the rebuilt-pipeline stages from the raw dataset files. It does not rerun the IBM hardware measurement (a real device run) or the original-pipeline results that need data we do not release; see the Reproducibility section of the paper.

## 0. Read this first

* **It will not give the paper's exact numbers for everything.** The NetFlow samples are drawn again from your full files. The v3 and new v2 samples may not be byte-identical to the paper's (a v3 check matched the counts of all four files but the bytes of only two; `datasets/prepare.py` tells you), and the three older v2 samples cannot be reproduced, so the classical NetFlow and quantum numbers will move by sampling variation. See `datasets/README.md`, section 2.
* It takes about **14 hours** on a 2-core laptop (estimate, not measured; more cores do not speed it up much). Put the Mac on power. The script uses `caffeinate` so the Mac does not sleep.
* It overwrites the tracked result files in this clone. **Do not `git commit`.** To restore the paper's files: `git checkout -- classical benchmark/results quantum/results quantum/hw_package results paper`.
* It never asks for a key or password. Do not type any. The IBM part is not run.

## 1. Get the code

```bash
git clone https://github.com/YKMadhav/hq-ids-029.git
cd hq-ids-029
```

## 2. Put the data in `datasets/raw/`

The exact file list, sizes and sources are in `datasets/README.md`. Short version: the 2 official UNSW-NB15 CSVs (`UNSW_NB15_training-set.csv`, `UNSW_NB15_testing-set.csv`) into `raw/unsw_nb15/`, `train_test_network.csv` into `raw/ton_iot/`, `cicids2017_raw.csv` (the 20 MB sample, from the author's project files) into `raw/cic_ids2017/`,
the three NetFlow v2 bags into `raw/netflow_v2/` and the four NetFlow v3 bags into `raw/netflow_v3/` (whole downloaded folders are fine). You need about 40 GB of free disk space.

## 3. Install what the script cannot

* **Python 3.11, 3.12 or 3.13** to start it (`python3 --version`). The script builds its own environment `.venv-full`, so nothing else is touched.
  If `python3` is older, use a newer one: `/path/to/python3.12 run_everything.py`.
* **Python 3.11** *as well* (command `python3.11`) for the original forensic pipeline. Without it that one stage (`o_reproduce`, about 4 h) is skipped and reported as skipped.
* **A TeX distribution** with `latexmk` (for example BasicTeX plus `adjustbox`) only for the paper PDF. Without it that stage is skipped; the paper numbers are still generated.

## 4. Run

```bash
python3 run_everything.py --dry-run        # shows the checks and the plan, runs nothing
python3 run_everything.py --quick --yes    # optional smoke test: minutes, meaningless numbers, proves the whole chain works on your machine
git checkout -- classical benchmark/results quantum/results quantum/hw_package results paper    # undo the smoke test's results
python3 run_everything.py                  # the real run (asks you to type YES)
```

If the machine is interrupted, continue with `python3 run_everything.py --from <stage>` (the stage names are in the `reproduction/logs/summary.json` of the interrupted run).
If the pinned package install fails (very new Python or Apple silicon), try `python3 run_everything.py --loose` (unpinned packages; results can differ slightly).
Robustness variants: `--seed 7` (another random sample) or `--cap-scale 5` (5x larger samples). Those are separate experiments, so do not overwrite the main run's bundle.

## 5. What you get back

At the end the script prints the name of `results_bundle_<date>.zip` (a few MB: every result file, the per-stage logs, `reproduction/logs/macro_comparison.csv` with every paper number next to its rerun value, `FULL_MODE_INFO.json` with the data hashes and row counts, the environment and the git state).
**Send me that file.** If a stage fails the run continues; the failed stages are listed in `reproduction/logs/summary.json` and in the bundle.

## 6. If something goes wrong

* `datasets/prepare.py` stops with "MISSING raw files": it lists exactly which file names it could not find under which folder.
* A UNSW or ToN file "DIFFERENT" from the paper's hash: you have another release or a re-saved copy. Fix it; do not continue, or the numbers are not comparable.
* A stage failed: read `reproduction/logs/<stage>.log` (last 30 lines) and send me that.

## If the run was interrupted and result files were committed

The comparison with the paper uses `origin/main` as its baseline (the paper's committed files), not `HEAD`, so a commit of partial results on this branch cannot turn the comparison green. To redo only the comparison and the bundle without running any experiment: `python3 run_everything.py --verify-only` (`--baseline REF` overrides the baseline).
