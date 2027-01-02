# Remediation status: evaluation boundary audit

> **Historical status record.** For the present state see `README.md`.

An audit found that the former `classical/tune.py` pooled official UNSW-NB15
training and testing rows before selecting hyperparameters. This is a status
record, not a new result report.

## Corrected in code

- `classical/tune.py` now selects hyperparameters only from the official
  training partition. The official test partition is read only for final
  `B_official` evaluation.
- Cross-partition feature-vector twins are removed from both partitions before
  fitting or final evaluation, with a disjointness assertion.
- The secondary score is explicitly named `A_train_internal`.
- `experiments.common.compute_metrics` and the official held-out summary now
  include PR-AUC. Existing CSVs predate this field and must be regenerated.
- `tests/test_tuning_protocol.py` prevents a return to pooled train/test tuning.

## Completed corrected rerun

The official UNSW training/testing CSVs were supplied locally on 2026-12-26.
The corrected tuner, its dependent `classical/directions.py` stages, the three
official held-out evaluations, and `scripts/generate_paper_numbers.py` were
rerun using the project Python 3.11 environment. The regenerated tuning,
threshold, extra-family, artifact, seed and unsupervised tables are now the
current artifacts in this revision. The paper includes PR-AUC in its primary
tables and explicitly records the main study's exploratory test exposure.

`active_labelling.csv`, transfer, calibration and NetFlow-direction outputs do
not depend on the corrected tuning file and were not rerun in this remediation.
Their existing reproducibility qualifications remain in the manuscript.

## Audit disposition

- The existing testbed-feature ablation is
  `scripts/run_grouped_artifact_ablation.py`; it is exploratory sample evidence,
  not an official-split substitute.
- `directions/extra.csv` was regenerated from the corrected tuning parameters.
  `active_labelling.csv` is a separate NetFlow-direction experiment and retains
  its existing provenance and reproducibility caveats.
- `paper/paper.tex` already discloses that reproducibility-comparison values
  come from a hand-filled JSON; they remain outside the generated-result claim
  until a machine-readable generator is supplied.
- No licence was added: the owner must choose one and confirm redistribution
  rights for every committed data artifact. No branches were deleted.

## Follow-up, 2026-12-26

The official held-out results had been overwritten by a rerun on another machine; the Linux (second platform)
files were restored from `reproduction/replication_runs/`. `tune.py` now uses the same test partition as
`directions.py`. Tuning and the direction stages were rerun on x86-64 Linux, 2 CPU, Python 3.13.
An MIT licence was added for the code.
