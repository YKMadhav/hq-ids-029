# UC-029 novel-detection follow-up

This follow-up is separate from `results/` and the earlier UC-029 study. It
adds runnable, low-FPR CTU-13 experiments without replacing prior result
artifacts.

## Protocol

`python -m uc029.run_novel_detection --protocols future_time leave_capture leave_family`
reads the existing local CTU-13 capture paths and writes a new
`uc029/novel_detection/results/per_scenario.csv`. Existing outputs are never
overwritten unless `--force` is passed. Use `--scenarios` and `--seed` to
select a reproducible subset.

- **Benign transitions:** per-capture chronological 60/20/20 splits; features
  are current same-edge flow magnitudes, log differences from its prior flow,
  and inter-flow time. The nearest-neighbor support is fitted on Normal rows
  only.
- **Grouped edges:** aggregate source/destination/protocol edges into 60-second
  windows, then score edge rarity and robust count/volume departures using
  Normal training windows. Timestamp groups are split after aggregation to
  avoid splitting a window; a group-window is attack-labeled if any constituent
  flow is labeled Botnet.
- **Residual controls:** train-only one-hot ridge residualization of transition
  features against source or family, followed by the same benign-only distance
  detector. These are linear controls, not adversarial neural models.
- **Thresholds:** every detector reports conservative empirical fixed-FPR and
  split-conformal thresholds at 0.01%, 0.1%, and 1%. The fixed-FPR threshold
  allows at most `floor(target_fpr * calibration_normals)` calibration alarms,
  including ties.
- **Protocols:** future-time-within-capture, leave-one-capture-out, and
  leave-one-family-out followed by later-time calibration/test in the held-out
  capture. Cross-capture/family training uses Normal rows from remaining
  captures only; source/family nuisance regressors are fit on those same rows.
- **Intervals:** per-scenario exact binomial intervals accompany realized test
  FPR and recall. Percentile intervals resample whole 10-minute test blocks;
  fewer than two blocks are explicitly unscorable. These intervals do not
  correct for all serial dependence or capture selection.
- **Episode/delay:** no detection delay is inferred without episode identifiers.
  CTU-13 flow labels do not establish episode start times, so delay remains
  unavailable rather than being treated as zero.

Split-conformal coverage is finite-sample only under exchangeability of
calibration and future observations. The future-time, capture, and family
protocols intentionally measure distribution shift; their realized FPR and
intervals are descriptive under that shift, not a guarantee. Grouped FPR units
are edge-windows, not individual flows.

## Results and data availability

The local CTU-13 data became available after the initial implementation. The
bounded resumed run completed **future-time-within-capture, scenario 42
(Neris), seed 42 only**. All 24 requested rows (four detectors, three target
FPRs, and two threshold methods) scored. The remaining 456 scenario/protocol
rows are `not_run_bounded_resume`; those protocols were not run in this bounded
continuation and should not be read as zeros or as failed detector results.

The input selected by the repository helper was
`scenario42/capture20110810.binetflow` (386,629,271 bytes; SHA-256
`be09f7f6a06beef0134152dc88bff85f0027db4affe07b3fbe956bbb49be5430`). The
provenance manifest records this direct-download copy as bytewise row-multiset
equivalent to the archive extraction, with a different row order. These data
remain local and ignored by Git. The test period was
2011-08-10 14:52:42.757855 through 15:54:07.198435; the calibration period
starts at 13:36:58.280915.

At the 1% target, scenario 42 results were:

| detector | threshold | realized FPR (exact 95% CI) | recall (exact 95% CI) | block-bootstrap FPR 95% interval |
|---|---|---:|---:|---:|
| benign transition 1-NN | fixed-FPR | 1.353% (1.024–1.754%) | 2.189% (1.899–2.510%) | 0.807–2.225% |
| benign transition 1-NN | split conformal | 1.329% (1.003–1.727%) | 2.134% (1.848–2.451%) | 0.806–2.219% |
| source-residual transition 1-NN | fixed-FPR | 1.571% (1.214–1.998%) | 13.832% (13.131–14.557%) | 0.968–2.712% |
| source-residual transition 1-NN | split conformal | 1.571% (1.214–1.998%) | 13.603% (12.906–14.323%) | 0.968–2.712% |
| family-residual transition 1-NN | fixed-FPR | 1.353% (1.024–1.754%) | 2.189% (1.899–2.510%) | 0.807–2.225% |
| family-residual transition 1-NN | split conformal | 1.329% (1.003–1.727%) | 2.134% (1.848–2.451%) | 0.806–2.219% |
| benign grouped edge | fixed-FPR | 0.465% (0.127–1.187%) | 0.234% (0.101–0.461%) | 0.052–0.851% |
| benign grouped edge | split conformal | 0.465% (0.127–1.187%) | 0.088% (0.018–0.257%) | 0.052–0.851% |

At the 0.01% and 0.1% targets, the transition detectors produced zero
scenario-42 test alerts and zero recall. The grouped-edge detector also had
zero recall at those operating points; its fixed-FPR 0.1% threshold yielded
0.233% realized FPR on edge-windows. Exact per-detector values and intervals
for every setting are in `novel_detection/results/per_scenario.csv`. The
family-residual result matches the unresidualized detector because a single
capture has only one family; it does not establish a family-generalization
effect.

The 10-minute block bootstrap used seven test blocks for this capture. It is
descriptive and does not eliminate residual serial dependence. Split-conformal
coverage requires exchangeability, which is not established under temporal or
capture shift. Flow-level FPRs and edge-window FPRs have different units. No
episode identifiers were available, so delay is unscorable.

Self-supervised contrastive adaptation remains unimplemented; a single bounded
capture run does not support a few-benign-shot adaptation protocol. No claim
of unseen-attack detection or quantum advantage is made.
