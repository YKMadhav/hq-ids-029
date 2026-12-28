# CTU-13 operational evaluation results

## Scope and source

This report summarizes the fixed-seed-42 operational experiments defined in
[`CTU13_PROTOCOL.md`](CTU13_PROTOCOL.md). They are distinct evaluations:
future-time within a scenario, leave-one-botnet-family-out (LOFO), and
leave-one-scenario-out (LOSO). The 13 captures are from the same network;
LOSO is not cross-network generalization. LOFO excludes all captures assigned
to the held-out family from model fitting, while both held-out protocols retain
a prior target-scenario Normal-only calibration interval.

The publisher identifies the CTU-13 dataset as CC-BY 2.0 and its official
overview links the associated backup. The archive used here was user-staged;
its transfer from the publisher was not independently observed. The archive
SHA-256 is
`1f8daeca146131a368b432b2d8625de5e4429bce833f3e4cf4bea8312344ab7f`.
Per-capture hashes, attribution, and the source limitation are recorded in
[`../data/ctu13_archive_manifest.json`](../data/ctu13_archive_manifest.json)
and [`../data/CTU13_PROVENANCE.md`](../data/CTU13_PROVENANCE.md). Raw data
remains outside Git.

## Protocol

Flows are ordered by completion time (`StartTime + Dur`) and split
chronologically 60/20/20 for fitting, calibration, and test within each
scenario. Preprocessing is fitted only on model-fit rows. For held-out
protocols, fit rows are drawn only from allowed non-held-out scenarios; the
held-out scenario's prior Normal-only calibration rows are used to set and
freeze its threshold. The threshold is the higher empirical order statistic
at a 0.1% false-positive target. Models are nearest-Normal distance and RBF
one-class SVM (Normal-only), plus logistic regression, Random Forest, and
XGBoost (supervised controls). The supervised controls use the same
deterministic source-scenario/label-stratified fit sample; model and sample
caps are detailed in each JSON report.

The pass gate, applied separately per model, requires achieved FPR at most
0.2% in at least 11 of 13 scenarios. Per-scenario recall and FPR intervals are
exact two-sided 95% Clopper-Pearson intervals. Aggregate recall/FPR and false
alerts below are medians of the per-scenario measures; they are not
confidence intervals. The primary evaluation uses one seed. Scenario 48 has
no Botnet test positives, so its recall is unavailable; its FPR remains
scorable and contributes to the gate. No episode identifiers support a
detection-delay measure.

## Results

| Evaluation | Model | Median recall | Median FPR | False alerts per million Normal flows | Scenarios within FPR gate |
|---|---|---:|---:|---:|---:|
| Future time | Logistic regression | 0.083 | 0.350% | 3,497 | 3/13 |
| Future time | RBF one-class SVM | 0.000 | 0.229% | 2,285 | 6/13 |
| Future time | Random Forest | 0.968 | 0.29% | 2,874 | 3/13 |
| Future time | XGBoost | 0.941 | 0.160% | 1,604 | 7/13 |
| Leave family out | 1-NN (Normal-only distance) | 0.000 | 0.260% | 2,600 | 6/13 |
| Leave family out | Logistic regression | 0.077 | 0.137% | 1,370 | 8/13 |
| Leave family out | Random Forest | 0.882 | 0.287% | 2,874 | 4/13 |
| Leave family out | RBF one-class SVM | 0.000 | 0.183% | 1,827 | 7/13 |
| Leave family out | XGBoost | 0.837 | 0.350% | 3,497 | 2/13 |
| Leave scenario out | 1-NN (Normal-only distance) | 0.000 | 0.208% | 2,080 | 6/13 |
| Leave scenario out | Logistic regression | 0.203 | 0.160% | 1,600 | 7/13 |
| Leave scenario out | Random Forest | 0.883 | 0.343% | 3,432 | 3/13 |
| Leave scenario out | RBF one-class SVM | 0.000 | 0.275% | 2,745 | 6/13 |
| Leave scenario out | XGBoost | 0.837 | 0.287% | 2,874 | 5/13 |

No model met the 11-of-13 alert-burden gate in either held-out protocol. The
supervised controls often had higher recall medians, but their achieved FPRs
frequently exceeded the limit. This is a negative operational result at the
specified operating point, not evidence that the threshold generalizes to
other networks. The publisher-supplied Normal/Botnet labels are not
independent ground truth. No quantum model was included in these comparisons,
and no quantum-advantage conclusion is supported.

## Reproduction and artifacts

```sh
python -m benchmark.ctu13_holdout_benchmark --protocol leave_family --seed 42
python -m benchmark.ctu13_holdout_benchmark --protocol leave_scenario --seed 42
pytest -q tests/test_ctu13_benchmark.py tests/test_paper_numbers.py
python scripts/generate_paper_numbers.py
```

Each hold-out protocol has committed detailed per-scenario scores, a
model-level pass-gate summary, a family-grouped summary, and a JSON report in
`benchmark/results/ctu13_13_scenarios_leave_{family,scenario}_*`. The
future-time artifacts are preserved at
`benchmark/results/ctu13_13_scenarios_future_time_*`. A repeated seed-42
execution reproduced every non-timing score, count, threshold, and interval
field in the LOFO and LOSO detail files exactly; measured fit/scoring time and
derived throughput vary by run.

## Correction, 28 Dec 2026

Future-time recall for scenario 48 (no Botnet test rows) was counted as 0; it is now
unavailable, and the future-time models were rerun from the 13 capture files using
the timestamp-group split. The rerun updated the future-time detailed/summary
artifacts and the generated CTU-13 table; no LOFO or LOSO artifact was altered.

## UC-029 algorithm follow-up preflight, 28 Dec 2026

The current worktree does not contain the raw inputs needed to execute the
requested source-conditional, risk-controlled, or quantum comparisons:
`datasets/raw/ctu13/extracted/`, the staged
`datasets/raw/ctu13/CTU-13-Dataset.tar.bz2`, and the retained direct-download
capture `datasets/raw/ctu13/scenario42/capture20110810.binetflow` are all
absent. The committed aggregate reports cannot substitute for per-flow records,
source/capture identifiers, or benign-only calibration and test partitions.
Accordingly, no new A–D scores or claims are reported, and no benchmark result
artifacts were regenerated. Restore the inputs with the provenance and licence
records above before running those arms. Detection delay remains unavailable:
the existing flow aggregates do not provide defensible episode identifiers
and onset timestamps.
