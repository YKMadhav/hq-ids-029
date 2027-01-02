# UC-029 algorithm follow-up

## Data and scope

The follow-up reads the 13 CTU-13 detailed bidirectional flow captures from
the ignored `datasets/raw/ctu13/` path. The input archive SHA-256 is
`1f8daeca146131a368b432b2d8625de5e4429bce833f3e4cf4bea8312344ab7f`; the
archive and each extracted capture were verified against
`data/ctu13_archive_manifest.json`. Raw files remain outside Git. The publisher
identifies CTU-13 as CC-BY 2.0; attribution and the archive-transfer limitation
are preserved in [`../data/CTU13_PROVENANCE.md`](../data/CTU13_PROVENANCE.md).

The repository also contains UNSW/CIC aligned exploratory tables, but their
provenance documents incompatible field semantics, matched label order, and
missing capture IDs. They were not used as cross-source evidence. CTU-13's 13
captures all come from one network/source, so leave-source-out results cannot
be estimated from these data. The primary A/B comparison is leave-capture-out
over scenarios 42–54; this is same-network evidence, not cross-network
generalization.

Only six numeric flow features (`Dur`, `TotPkts`, `TotBytes`, `SrcBytes`,
`sTos`, `dTos`) are used in these follow-up models. Addresses, ports, labels,
and timestamps are excluded from model inputs. Each held capture uses the
existing timestamp-group 60/20/20 fit/calibration/test split. Target labels
identify the explicitly permitted benign support and Normal calibration rows;
target Botnet rows do not enter fitting or calibration, and test labels are
used only for final metrics. A uses 20 target benign support rows sampled from
the earlier fit interval; attack labels are not accepted by its adaptation API.

## A — source-conditioned benign-only density

The baseline is a Ledoit–Wolf Gaussian density fit on at most 12,000 Normal
flows, proportionally sampled across allowed source captures. The adapted arm
shrinks that source distribution toward a density fit on 20 benign-only
target-capture shots.
Scaling is fit on source Normal rows. Three operating points use a conservative
finite-sample upper-tail threshold from held-out target Normal calibration
scores. At least 9,999, 999, and 99 calibration Normal rows are required to
resolve 0.01%, 0.1%, and 1% respectively; insufficient folds are reported as
unresolvable, not as zero-FPR results.

| Arm | Target FPR | Captures scored / 13 | Median realized FPR | Median recall | Capture-bootstrap mean FPR, 95% interval |
|---|---:|---:|---:|---:|---:|
| Source-only | 0.01% | 2 | 0.0496% | 0.000% | 0.0496% (0.0492–0.0500%) |
| Source-only | 0.1% | 10 | 0.1582% | 0.000% | 0.1726% (0.0976–0.2442%) |
| Source-only | 1% | 13 | 1.6682% | 0.2436% | 2.7433% (1.4540–4.3343%) |
| Target-benign-conditioned | 0.01% | 2 | 0.0320% | 0.000% | 0.0320% (0.0141–0.0500%) |
| Target-benign-conditioned | 0.1% | 10 | 0.1450% | 0.000% | 0.1552% (0.0819–0.2233%) |
| Target-benign-conditioned | 1% | 13 | 1.4854% | 0.3004% | 2.7376% (1.4382–4.3307%) |

The bootstrap resamples captures, not flow rows or seeds. Its mean intervals
are descriptive; the captures share a network and some families, so they are
not independent network/family replicates. Low recall and calibration
resolution limit interpretation.

## B — conformal/risk-controlled alerting

A 100-tree Random Forest scorer (at most 20,000 source fit rows) is wrapped by
split conformal p-values calibrated on held-out target Normal scores only.
Ties are handled conservatively. The finite-sample marginal risk guarantee
requires exchangeability between calibration and future Normal scores. It does
not survive arbitrary time, capture, or label shift; `shift_failure` records
an observed test FPR above the nominal target and does not claim a cause.

| Target FPR | Captures scored / 13 | Captures with observed shift failure | Median realized FPR | Median recall | Capture-bootstrap mean FPR, 95% interval |
|---:|---:|---:|---:|---:|---:|
| 0.01% | 2 | 0 / 2 | 0.0000% | 0.00% | 0.0000% (0.0000–0.0000%) |
| 0.1% | 10 | 6 / 10 | 0.4458% | 39.29% | 0.4665% (0.1840–0.7846%) |
| 1% | 13 | 7 / 13 | 1.0969% | 92.26% | 3.1395% (1.3469–5.1863%) |

The 1% row was corrected on 2027-01-02 to match `benchmark/results/uc029_algorithm_followup/a_b_fixed_fpr.csv` and `a_b_summary.json` (it read 1.1417%, 91.47% and 2.8120%, 1.3503–4.5386%). Why it differed is not established.

The narrow nominal targets are unresolvable in 11 captures at 0.01% and 3
captures at 0.1%, owing to too few Normal calibration rows. The observed
exceedances show why conformal calibration is not a guarantee under the
capture/time shifts present here.

## C — fidelity-kernel one-class and classical controls

One leave-capture-out feasibility fold (scenario 44) uses six numeric features,
`q=6`, at most 3,000 total rows per kernel computation, and six validation
candidates per arm. Source validation selects a fidelity-kernel one-class SVM,
an RBF-SVM, and a 512-component random-Fourier-feature linear SVM. The quantum
kernel is the exact analytic fidelity for a product `RY` angle embedding,
equivalent to noiseless statevector simulation; it is not a hardware result.
The target calibration set contains 300 Normal rows, and the target test is
capped at 500 rows.

| Arm | Selected setting | Test AUC | TPR at 1% calibrated target | Realized test FPR |
|---|---|---:|---:|---:|
| Fidelity-kernel OCSVM | `nu=0.001` | 0.3195 | 0.00% | 14.70% |
| RBF-SVM | `C=10`, `gamma=0.01` | 0.9181 | 99.47% | 14.70% |
| RFF-SVM | `C=10`, `gamma=0.01`, 512 components | 0.9144 | 99.47% | 15.02% |

**This is not a like-for-like comparison.** The fidelity arm is a one-class
model fitted on benign rows, while the RBF and RFF arms are supervised models
fitted on attack labels. The product `RY` kernel is also computable classically
in closed form.

Only exact simulation was run. Shot simulation, noisy simulation, and hardware
execution are separate evidence classes and were not run. The target-capture
FPR exceedance is material; this single bounded fold supports no
quantum-advantage claim.

## D — quantum-circuit score plus XGBoost

The comparison uses the existing hybrid variational circuit classifier to
produce quantum scores. Two-fold out-of-fold scores train the XGBoost stacker,
so no training row's in-sample circuit score is used as its meta-feature.
Baseline and stacked XGBoost use the same 256 training rows and fixed model
settings; test capture 42 is sampled to 500 rows. Preprocessing is fit inside each
cross-fit training fold. Across 30 paired model seeds, mean baseline AUC was
0.904702 and mean stacked AUC was 0.903384, for a paired gain of **−0.001318**
(paired two-sided test `p=0.1640`; Holm-adjusted `p=0.1640`). The required
`0.002` gain guard failed, so the stacking claim is not supported. The seeds
are model sensitivity replicates, not independent captures; this single-capture
test is not a dataset-level significance claim.

## E — detection delay

Unavailable. The flow records have `StartTime` and `Dur`, but no defensible
episode identifiers or episode onset timestamps. Flow completion time alone
cannot establish attack-episode detection delay.

## Reproduction

Run each bounded phase independently; the default output directory is a new
aggregate-only path under `benchmark/results/uc029_algorithm_followup/`.
Existing outputs are not overwritten unless `--overwrite` is explicitly used.

```sh
python -m benchmark.run_uc029_algorithm_followup --phase ab
python -m benchmark.run_uc029_algorithm_followup --phase c
python -m benchmark.run_uc029_algorithm_followup --phase d
pytest -q tests/test_uc029_algorithm_followup.py
```

The committed CSV/JSON files in that directory contain per-capture aggregate
metrics, calibration-resolution statuses, the capture bootstrap summaries,
the paired 30-seed AUC values, and exact-simulation metadata. They contain no
raw flows or per-flow scores.
