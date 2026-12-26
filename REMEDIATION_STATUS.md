# Remediation status: evaluation boundary audit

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

## Publication gate

The committed `classical/tuning/best_params.json`,
`classical/tuning/tuned_vs_default.csv`, and files whose scripts read those
parameters are historical. Do not cite the extended-classical tuning, threshold,
extra-family, artifact, seed, active-labelling, or transfer tables until they
are regenerated from corrected tuning output.

The official UNSW training/testing CSVs are not included in this checkout. When
they are available, run the corrected tuner, all dependent
`classical/directions.py` stages, and the paper-number generator; retain the
resulting data hashes and run manifest.

## Audit disposition

- The existing testbed-feature ablation is
  `scripts/run_grouped_artifact_ablation.py`; it is exploratory sample evidence,
  not an official-split substitute.
- `active_labelling.csv` and `directions/extra.csv` use the historical tuning
  parameters and are stale pending the rerun.
- `paper/paper.tex` already discloses that reproducibility-comparison values
  come from a hand-filled JSON; they remain outside the generated-result claim
  until a machine-readable generator is supplied.
- No licence was added: the owner must choose one and confirm redistribution
  rights for every committed data artifact. No branches were deleted or remote
  changes pushed.
