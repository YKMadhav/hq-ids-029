# CTU-13 operational evaluation protocol

**Status:** the primary seed-42 future-time, leave-one-family-out, and
leave-one-scenario-out evaluations are complete. Results are recorded in
`research/CTU13_OPERATIONAL_RESULTS.md` and the committed per-scenario CSV/JSON
artifacts under `benchmark/results/`.
The approved data source is the CTU-13 publisher's detailed bidirectional
NetFlow labeling. The publisher states CC-BY 2.0; raw captures must stay outside
Git. Record each downloaded file's canonical publisher URL, retrieval date,
byte size, and SHA-256 before use, and include the published attribution.

## Scenario and family grouping

The publisher's scenario README pages identify the following probable malware
families. Hold out the entire family group, not a single capture, for the
leave-one-family-out evaluation.

| CTU-13 scenario | Publisher capture | Botnet family |
|---:|---:|---|
| 1 | Botnet-42 | Neris |
| 2 | Botnet-43 | Neris |
| 3 | Botnet-44 | Rbot |
| 4 | Botnet-45 | Rbot |
| 5 | Botnet-46 | Virut |
| 6 | Botnet-47 | DonBot |
| 7 | Botnet-48 | Sogou |
| 8 | Botnet-49 | Murlo |
| 9 | Botnet-50 | Neris |
| 10 | Botnet-51 | Rbot |
| 11 | Botnet-52 | Rbot |
| 12 | Botnet-53 | NSIS.ay |
| 13 | Botnet-54 | Virut |

Sources: [CTU-13 dataset overview and licence](https://www.stratosphereips.org/datasets-overview);
[publisher scenario directories](https://mcfp.felk.cvut.cz/publicDatasets/).
Family names are publisher-reported probable names, not independently verified
malware attribution.

## Labels, features, and time

Use the detailed bidirectional flow file for each scenario. Retain only
publisher-labeled `Normal` and `Botnet` flows; exclude `Background`, unknown,
and ambiguous labels from binary detection metrics. Report raw, excluded, and
retained row counts and class prevalence separately for every scenario.

Define the alert time as flow completion, `StartTime + Dur`, because the
selected flow aggregates are only available when the flow closes. Use
`Dur`, `TotPkts`, `TotBytes`, `SrcBytes`, `sTos`, `dTos`, and `Proto`; exclude
addresses, ports, flow identifiers, timestamps as model inputs, and all label-
derived fields. Fit imputation, scaling, and protocol encoding on fit data
only; map unseen protocol categories to an all-zero indicator. Keep equal
completion timestamps together at split boundaries. Audit exact raw-row
duplicates and repeated feature signatures; report rather than silently remove
recurring behavioral signatures.

## Evaluation splits

Run and report these settings separately; none substitutes for another.

1. **Future-time within scenario:** sort each scenario by flow-completion time.
   Use the first 60% for fitting, the next 20% for threshold calibration, and
   the final 20% for the future test. Calibration uses only `Normal` rows from
   that prior interval. This measures future-time performance on a family
   already represented in training; it is not novel-family evidence.
2. **Leave-one-family-out:** perform seven folds, holding out every scenario
   belonging to one family together. Fit on the first 60% of each scenario in
   the other families. For each held-out scenario, use its next 20% only for
   benign calibration and its final 20% only for test. Do not expose the
   held-out family's Botnet labels to fitting, tuning, or calibration. The
   target-scenario benign calibration is an explicit prior benign-only
   calibration allowance, not target-family supervision. This is a family
   generalization test, not a globally chronological cross-capture test.
3. **Leave-one-scenario-out:** hold out one capture at a time; fit on the first
   60% of the other scenarios, calibrate on the held-out scenario's next 20%
   benign-only interval, and test on its final 20%. A botnet family may occur
   in the fitting scenarios, so this tests scenario transfer, not unseen-family
   detection. All CTU-13 captures are from the same network; this is not
   cross-network/source generalization.

Within each scenario, partitions are disjoint and chronological. The target
60/20/20 boundaries are computed over eligible binary-labeled flows after
sorting by flow-completion time. Equal completion timestamps must remain in the
same partition; choose the nearest timestamp-group boundary to each target
fraction, breaking distance ties toward the earlier boundary. Report realized
counts/fractions and exact timestamps at every boundary; timestamp ties can
make the realized fractions differ from 60/20/20.
If a scenario lacks enough benign calibration or test rows to calculate the
threshold or false-positive rate, report it as unscorable; it does not count
toward the pass gate.

## Models and fitting

Use the same permitted input fields and fit partitions for:

* Supervised controls: logistic regression, Random Forest, and XGBoost, trained
  on fit-period `Normal`/`Botnet` labels from the allowed training scenarios.
* Normal-only anomaly baselines: Euclidean distance to the nearest Normal
  fit flow and RBF one-class SVM, fitted only on fit-period `Normal` flows.
* Quantum-inspired controls: the repository's continuous-input MPS and TTN
  feature maps with a logistic head, when compute permits. These are not
  quantum-native models.
* Quantum-kernel or hybrid models are optional feasibility experiments only;
  include them in a comparison only with the same split, features, calibration
  data, and an appropriate classical control. Do not make a quantum-advantage
  claim from these results.

Freeze features, hyperparameters, and model selection before each test
partition. Any tuning must use only training data and its internal
chronological validation; neither calibration nor test labels may select
features or hyperparameters. Use seed 42 for the primary pass-gate result.
Additional fixed seeds may be reported as sensitivity analyses, but seeds are
not independent scenarios.

**Compute-bounded implementation for the family/scenario hold-out extension:**
the full allowed fit windows remain the sampling pools, but the three
supervised models use the same deterministic, proportional stratified sample
of at most 500,000 fit rows, grouped by source scenario and Normal/Botnet label.
The two normal-only distance/kernel models use at most 5,000 fit-period Normal
rows, proportionally sampled by source scenario. The Random Forest uses 100
trees with at most 100,000 bootstrap rows per tree. This fixed seed-42 sampling
is a declared compute bound, not full-pool fitting; report both each full
fit-pool count and the actual model training count. It applies only to the new
hold-out extension: the already-generated future-time artifacts and their
fitting are preserved unchanged.

Run the hold-out protocols after the 13 archive-extracted `.binetflow` files
are present at `datasets/raw/ctu13/extracted/`:

```sh
python -m benchmark.ctu13_holdout_benchmark --protocol leave_family --seed 42
python -m benchmark.ctu13_holdout_benchmark --protocol leave_scenario --seed 42
pytest -q tests/test_ctu13_benchmark.py
```

Each run writes detailed scenario rows, a model pass-gate summary, a
family-grouped summary, and a JSON report under `benchmark/results/`. It does
not overwrite the historical future-time files.

## Threshold, metrics, uncertainty, and pass gate

Orient every model score so larger means more anomalous. For each scenario and
model, choose the threshold as the empirical 99.9th percentile of scores on
that scenario's preceding benign-only calibration interval, using the
conservative higher order statistic. Freeze that threshold for the test
interval; never adjust it using test labels or observed test FPR.

Report per scenario and model: recall, test false-positive rate (FP / Normal
test flows), false alerts per million Normal flows, false alerts per million
total test flows, precision, confusion counts, class prevalence, threshold,
and exact split timestamps. Give exact 95% binomial intervals for per-scenario
recall and FPR, plus macro summaries across scenarios and family-grouped
summaries. Do not treat seeds or captures of the same family as independent
family replicates. Report fitting and inference latency/throughput when
measured, with hardware and timing scope; inference measurements must not be
presented as end-to-end detection time. Detection delay is unreported unless
the data provide defensible botnet episode identifiers and onset times.

**Numeric operational FPR gate, applied separately to each model:** the model
passes only if its held-out empirical FPR is at most **0.2% in at least 11 of
the 13 scenarios**, using the per-scenario thresholds calibrated at a **0.1%**
target and the primary seed. Missing or unscorable scenarios count as not
passing. This is an alert-burden gate, not evidence of useful recall; report
recall and uncertainty regardless of the gate result. A pass does not by
itself establish deployment readiness, novel-family performance (unless the
family-held-out protocol was run), or cross-network generalization.

## Reproducibility and evidence limits

Keep raw data out of Git under the repository's existing data policy. The
user-staged archive currently contains all 13 detailed flow files; archive
size/hash and extracted per-capture hashes are recorded in
`data/ctu13_archive_manifest.json`. The archive's transfer transaction was not
observed, and its Scenario 42 content was reconciled to the earlier direct
download by an exact row-multiset comparison; see `data/CTU13_PROVENANCE.md`.
The seed-42 outputs verify the split/threshold invariants and include per-
scenario counts, timestamps, intervals, and the achieved-FPR gate. No model
passes the specified gate in either held-out evaluation. These same-network
results do not establish cross-network generalization, deployment readiness,
or quantum advantage. The archive transfer itself was not independently
observed; preserve that source limitation when reusing the artifacts.

**Amendment, 28 Dec 2026 (after results):** the future-time recall of scenario 48 is now unavailable instead of 0. The future-time code uses the timestamp-group split and was rerun through `benchmark/rerun_ctu13_future_time.sh`; detailed and summary artifacts were regenerated and verified against the committed source code.
