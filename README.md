# Project HQ-IDS-029: hybrid quantum-classical network intrusion detection

**Result: we found no evidence of a quantum advantage.** On the official UNSW-NB15 split with duplicates
removed, XGBoost is ahead of the hybrid model, and training the quantum circuit was in no run
significantly better than bypassing or freezing it. The gap between the hybrid and a classical MLP
depends on the platform; `paper/paper.tex` gives every run side by side. This is research code, not a
deployable detector: false-positive rates are high.

## Which files are current

| What | Where |
|---|---|
| Manuscript (the authoritative account, with limits) | `paper/paper.tex` |
| Numbers in the manuscript | `results/PAPER_NUMBERS.json`, `paper/generated_numbers.tex` (made by `scripts/generate_paper_numbers.py`; some reproducibility figures are filled in by hand in `reproduction/rerun_comparison.json`) |
| Which file and script each table and figure comes from | `paper/TRACE_MAP.md` |
| How to rerun | `REPRODUCE.md`, `RUN_ON_MAC.md`, `datasets/README.md` |
| Reruns on other machines and audits | `reproduction/` |
| Historical, do not cite | `PROJECT_FINAL_REPORT.md`, `EXECUTION_LOG.md`, `SCIENTIFIC_STATUS.md`, `archive/` |

There are two pipelines. The *original* one (`src/`, `experiments/`, `qadv/`, `reproduce.sh`, Python 3.11)
is the audited UNSW-NB15 study and the advantage search. The *rebuilt* one (`classical/`, `benchmark/`,
`quantum/`, `run_everything.py`) is the classical study, the NetFlow benchmark, the matched controls and the
IBM hardware check. Full raw datasets are not in git; some samples and derived files are (`DATA_LICENCES.md` lists them).

Code licence: MIT (`LICENSE`). Data is not covered: see `DATA_LICENCES.md`.

## Rerunning

| Goal | Command | Notes |
|---|---|---|
| Check that the paper's numbers match the committed results | `python3 reproduction/verify_reproduction.py` | runs no experiment |
| Tests | `python3 -m pytest -q` | |
| Original pipeline | `bash reproduce.sh` | Python 3.11, `requirements.txt` |
| Rebuilt pipeline | `python3 run_everything.py` | `reproduction/requirements-rebuilt.txt`, `RUN_ON_MAC.md` |
| Check the NetFlow-v3 sampling from raw files | `data_prep/check_v3_reports.py` | Kaggle notebooks in `data_prep/` |

The experiment scripts overwrite tracked files under `results/` and append to `EXECUTION_LOG.md`. Run them in a
separate clone, or restore with `git checkout` afterwards. `experiments/generate_plots_and_report.py` also
rewrites the historical `PROJECT_FINAL_REPORT.md`.

## Layout

| Folder | Content |
|---|---|
| `src/`, `experiments/`, `qadv/`, `scripts/`, `configs/` | original pipeline, advantage search, number and figure generators |
| `classical/`, `benchmark/`, `quantum/` | rebuilt pipeline, NetFlow benchmark, controls, hardware check |
| `uc029/`, `quantum_native/`, `research/` | later exploratory work |
| `data/`, `data_prep/`, `datasets/` | tracked samples, sampling scripts, data instructions |
| `paper/`, `results/`, `reproduction/`, `tests/` | manuscript, saved results, reruns and audits, tests |

## Data

Raw datasets are downloaded from their publishers; `datasets/README.md` and `REPRODUCE.md` say which files are
needed and give checksums. Cite the dataset authors. The aligned cross-dataset inputs do not have verified
field meanings (`data/ALIGNED_DATA_PROVENANCE.md`).
