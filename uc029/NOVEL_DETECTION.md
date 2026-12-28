# UC-029 novel-detection follow-up

This follow-up is separate from `results/` and the earlier UC-029 study. It
adds runnable, low-FPR CTU-13 experiments without replacing prior result
artifacts.

## Protocol

`python -m uc029.run_novel_detection --protocols future_time leave_capture leave_family`
reads the existing local CTU-13 capture paths and writes a new
`uc029/novel_detection/results/per_scenario.csv`. Existing outputs are never
overwritten unless `--force` is passed. To resume one scenario/protocol into
existing results, pass one protocol and scenario with `--merge`; the runner
atomically replaces only that chunk's `not_run_bounded_resume` or
`unscorable_missing_local_capture` placeholders and refuses to replace scored
rows. Use `--scenarios` and `--seed` to select a reproducible subset.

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
bounded continuation completed all three protocols for scenarios 42–54 (seed
42): future-time-within-capture, leave-one-capture-out, and
leave-one-family-out followed by future-time scoring. All **936**
scenario/detector/target/method rows scored (13 scenarios × 3 protocols × 4
detectors × 3 target FPRs × 2 threshold methods); no placeholder or unrun rows
remain. In 72 rows, recall is explicitly
`unscorable_no_attack_test_rows` because that test partition contains no
attack-labeled targets; the recall field is blank, not zero. FPR remains
scored in those rows.

The input selected by the repository helper for the future-time Scenario 42
run was `scenario42/capture20110810.binetflow` (386,629,271 bytes; SHA-256
`be09f7f6a06beef0134152dc88bff85f0027db4affe07b3fbe956bbb49be5430`). The
leave-capture and leave-family analyses used the captures from the staged
13-capture archive. The direct-download Scenario 42 file and the archive's
Scenario 42 member have different bytewise SHA-256 values
(`be09f7f6a06beef0134152dc88bff85f0027db4affe07b3fbe956bbb49be5430` and
`d5fafadc606100b3dc4080dbf851a40d78c522c222576a0bcc375cbf13e0c106`),
but matching sorted-row SHA-256 values. They contain the same rows and
duplicate multiplicities in different orders. The user-staged archive is not
claimed to have an independently verified download transaction or publisher
checksum; its Scenario 42 row-multiset match corroborates that capture only.
All raw data remain local and ignored by Git. The test period was
2011-08-10 14:52:42.757855 through 15:54:07.198435; the calibration period
starts at 13:36:58.280915.

The per-scenario CSV records source-capture hashes for future-time rows only.
It does not enumerate all training and target capture hashes for the
leave-capture or leave-family protocols, so their complete input-file
fingerprint set is not embedded in those result rows. Archive provenance and
licensing details are in `data/CTU13_PROVENANCE.md`.

At the nominal 1% operating point, the following are descriptive medians and
ranges across the 13 scenarios and both threshold methods (26 scenario-method
observations per detector and protocol). Recall medians exclude the two
scenarios with no attack test rows (24 observations). These are not pooled
estimates; the two threshold methods share calibration/test data. Flow
detectors report flow-level FPR, while grouped-edge FPR is per edge-window.

| protocol | detector | median realized FPR (range) | median recall (range, scorable scenarios) |
|---|---|---:|---:|
| future-time | benign transition 1-NN | 3.131% (0.992–14.286%) | 12.471% (2.134–100%) |
| future-time | source-residual transition 1-NN | 3.065% (1.157–17.539%) | 54.264% (3.855–100%) |
| future-time | family-residual transition 1-NN | 3.131% (0.992–14.286%) | 12.471% (2.134–100%) |
| future-time | grouped edge | 2.324% (0.262–30.550%) | 0.085% (0–100%) |
| leave-capture | benign transition 1-NN | 1.736% (0.992–4.961%) | 13.149% (0.282–82.857%) |
| leave-capture | source-residual transition 1-NN | 1.655% (0.991–6.067%) | 81.476% (21.687–100%) |
| leave-capture | family-residual transition 1-NN | 1.676% (0.826–5.225%) | 11.308% (0.282–85.714%) |
| leave-capture | grouped edge | 2.567% (0–13.884%) | 10.723% (0–100%) |
| leave-family | benign transition 1-NN | 1.716% (1.098–4.897%) | 7.908% (0.282–60%) |
| leave-family | source-residual transition 1-NN | 1.666% (1.008–4.996%) | 82.372% (39.286–100%) |
| leave-family | family-residual transition 1-NN | 1.844% (1.054–4.923%) | 8.312% (0.282–54.286%) |
| leave-family | grouped edge | 3.150% (0–15.675%) | 1.660% (0–100%) |

These results show material realized-FPR overshoot and wide scenario variation
under time, capture, and family shifts; a nominal 1% target does not deliver a
stable 1% test FPR. At the 1% target the flow-detector bootstrap block counts
range from 1 to 63 (median 4 across scenario-method rows); grouped-edge counts
range from 1 to 32 (median 4). Interpret interval estimates with particular
caution when only one or a few blocks are available. The CSV retains
per-scenario exact-binomial intervals and block-bootstrap intervals for each
scorable result. No scenario pooling or aggregate guarantee is claimed.

The leave-family protocol is still scenario-specific: held-out families with
no attack-labeled test rows do not support recall claims. The residual
comparisons are controls, not evidence that the source-residual model is
generally superior; the large source-residual recall values in some scenarios
co-occur with FPR overshoot. For scenario 42, the family-residual detector
matches the unresidualized detector because a single capture has only one
family; it does not establish a family-generalization effect.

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
0.233% realized FPR on edge-windows. Exact per-detector values and intervals for every setting and scenario are in
`novel_detection/results/per_scenario.csv`.

The 10-minute block bootstrap used seven test blocks for this capture. It is
descriptive and does not eliminate residual serial dependence. Split-conformal
coverage requires exchangeability, which is not established under temporal or
capture shift. Flow-level FPRs and edge-window FPRs have different units. No
episode identifiers were available, so delay is unscorable.

Self-supervised contrastive adaptation remains unimplemented; a single bounded
capture run does not support a few-benign-shot adaptation protocol. No claim
of unseen-attack detection or quantum advantage is made.
