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

**Scoring population.** `transition_features` drops the first flow of every
(source, destination, protocol) edge because it has no predecessor. Those flows
are never scored, so one-off connections, which scans often produce, are outside
every transition-detector recall and FPR below.

**Source residualisation.** A source that is absent from the benign fit rows
gets only the global intercept subtracted, so it is treated differently from a
known source. No address-only control has been run; high source-residual recall
must not be read as attack detection.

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

In this table the medians and ranges pool both threshold methods (seed 42).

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

## Strict operating points, replication, and throughput

`strict_fpr_summary.csv` summarizes every protocol, detector, threshold method,
target (0.01%, 0.1%, 1%), and seed separately. It reports scenario medians and
min/max ranges for realized FPR and scorable recall, and counts recall rows
that are unscorable because there are no attack test rows. FPR is expressed
per flow for transition detectors and per edge-window for `benign_group_edge`;
these units must not be pooled. Fixed-FPR and split-conformal rows use the same
scenario split and calibration/test rows, so they are paired, not independent
replicates. Medians/ranges across scenario-method rows are descriptive, not
confidence intervals or pooled claims.

The resumable multi-seed runner is:

```sh
python -m uc029.run_novel_detection_batch \
  --seeds 42 43 --scenarios 42 43 --protocols future_time \
  --max-jobs 2 --timeout-seconds 300
```

Completed result chunks are identified by protocol, scenario, seed, detector,
threshold method, and target FPR. Each new chunk is atomically merged; a
completed chunk is skipped on resume, partial existing chunks are rejected,
and a timeout cannot publish half a result chunk. `runtime_pilot.csv` records
end-to-end wall seconds, flow-detector test observations and edge-window test
observations separately, their total per detector set, units/second, and the
Python/platform/CPU/library context. This is an end-to-end batch throughput
measure (data loading, fitting, and scoring), not a streaming or production
packet-processing benchmark. The denominator counts each detector's scored
test observations once, not each threshold/method metric row.

The initial seed-42 CTU-13 results at each target are shown below for the
source-residual flow detector and grouped-edge detector. Each cell is
median (min–max) over 13 scenario splits; recall is median over the 12
scorable attack scenarios (the other scenario has no attack test rows).
Fixed-FPR thresholds are shown to avoid counting the paired conformal
thresholds as separate replications. Flow and edge-window FPRs are different
units and are not combined.

| protocol | target FPR | source-residual FPR, flows | source-residual recall | grouped-edge FPR, edge-windows | grouped-edge recall |
|---|---:|---:|---:|---:|---:|
| future-time | 0.01% | 0.0212% (0–5.7377%) | 0% | 0.3852% (0–25.1440%) | 0% |
| future-time | 0.1% | 0.1910% (0–5.7377%) | 0.182% | 0.8853% (0–27.4152%) | 0% |
| future-time | 1% | 3.0982% (1.1570–17.5395%) | 54.426% | 2.7108% (0.3454–30.5502%) | 0.159% |
| leave-capture | 0.01% | 0.0043% (0–2.4590%) | 0% | 0.2801% (0–7.1429%) | 0.233% |
| leave-capture | 0.1% | 0.1318% (0.0242–2.4590%) | 0.957% | 0.3501% (0–7.1429%) | 0.295% |
| leave-capture | 1% | 2.1352% (0.9908–6.0674%) | 81.623% | 3.9916% (0–13.8836%) | 10.723% |
| leave-family | 0.01% | 0.0212% (0–2.4590%) | 0% | 0.2801% (0–7.1429%) | 0.233% |
| leave-family | 0.1% | 0.1685% (0–2.4590%) | 0.533% | 0.3501% (0–8.2214%) | 0.295% |
| leave-family | 1% | 1.7794% (1.0078–4.9959%) | 82.372% | 3.9916% (0–15.6750%) | 1.799% |

At the strictest target, even median grouped-edge FPR exceeds the nominal
0.01% target in every protocol, while flow-detector ranges include substantial
capture-specific spikes. The complete `strict_fpr_summary.csv` includes all
four detectors and both threshold methods, with recall eligibility counts.

### Bounded seed/capture pilot

The initial resumable pilot used seeds 42 and 43, future-time only, scenarios
42 and 43, with a 300-second per-chunk timeout. Seed 42 was already complete;
the runner skipped it and ran the two missing seed-43 chunks. The aggregate
`per_scenario.csv` now has 984 rows: 936 for the complete seed-42 matrix and
48 for seed 43 on those two captures only. This is a plumbing/cost/variance
pilot, not the proposed 30-seed evaluation. Scenarios 42 and 43 are separate
captures but both labeled Neris, so this pilot does not test between-family
replication.

The recorded end-to-end chunk times were 14.82 seconds (scenario 42, 44,102
detector test observations: 39,828 flow observations across three flow
detectors and 4,274 edge-windows) and 10.37 seconds (scenario 43, 18,783
observations: 16,959 flow observations and 1,824 edge-windows). Corresponding
end-to-end rates were about 2,976 and 1,812 detector test observations/sec.
The runs were on macOS 27.2 arm64, eight logical CPUs, Python 3.13.9,
NumPy 2.3.5, pandas 2.3.3, and scikit-learn 1.7.2. These are single-process
batch rates including load, transform, fit, and scoring; they are not
production throughput or quantum/classical comparisons.

For the two matched captures, paired seed-42/43 differences at target 0.01%
and 0.1% were zero in the saved test FPR/recall point estimates. At 1%, the
source-residual model's absolute seed difference had median 0.0967 percentage
points in FPR (maximum 0.1933 pp) and median 25.42 pp in recall (maximum
50.85 pp) across two captures and the two paired threshold methods. This large
but very small-sample variation reinforces that the earlier source-adjusted
recall lead is a research lead, not a stable operational result. The paired
methods are not independent replicates, and two captures cannot estimate
population variance.

## Data readiness for timeline and malware claims

The local raw-data inventory has CTU-13 only. The `datasets/raw` directories
for CICIDS2017, CSE-CIC-IDS2018, UNSW-NB15, TON_IoT, and the repository NetFlow
samples contain only `.gitkeep`; existing aligned CSVs are small historical
derivatives and do not supply validated event timelines. No additional data
were downloaded or staged.

| Candidate | Verified public description | Suitability and blockers before use |
|---|---|---|
| [CIC IoT Dataset 2023](https://www.unb.ca/cic/datasets/iotdataset-2023.html) | CIC describes 33 attacks in seven categories against 105 IoT devices, with PCAPs, feature CSVs, and supplementary collection/reproduction material. The linked research article is [CICIoT2023](https://doi.org/10.3390/s23135941). | Best next candidate for a more recent, independent controlled-lab traffic source and attack-family evaluation. The landing page does not itself establish per-episode onset/stop annotations or state a dataset license; verify these in the actual collection metadata and obtain/record applicable terms before acquisition or use. A controlled testbed does not substitute for enterprise SOC validation. |
| [CSE-CIC-IDS2018](https://www.unb.ca/cic/datasets/ids-2018.html) | CIC describes seven attack scenarios and provides traffic and machine logs; its published scenario descriptions give attack durations at day-level granularity. | Could support coarse chronological partitions and one botnet/infiltration case, but is older, controlled, and day-level duration is not proof of precise episode onset labels. License terms were not established from the fetched dataset page. |
| [IoT-23](https://zenodo.org/records/4743746) | The Zenodo record describes 20 malware captures and three benign-device captures from 2018–2019; its API metadata explicitly identifies CC BY 4.0. The project describes analyst-assigned Zeek connection labels and provides capture/malware metadata. | Strong candidate for malware-family and capture holdout after label-rule review, but it is not current-era traffic and the reviewed sources do not establish exact attack onset intervals. Preserve CC BY 4.0 attribution and verify per-capture timelines/label rules before use. |

These are leads, not approved inputs. The data-selection gate is: retain source
URL/version/checksum and explicit license; identify benign intervals and
attack-family/campaign labels; independently verify episode start/end times
against scenario logs or operator ground truth; and ensure train/calibration/
test partitions are capture- or campaign-disjoint and chronological where
appropriate. When onset cannot be established, report family/capture
classification or flow recall only; do not call it time-to-detection.

## Separate Kaggle multi-dataset evaluation (exploratory)

A separate corrected Kaggle notebook and its run artifacts are in
[`kaggle_corrected/`](kaggle_corrected/README.md). This is not a continuation
of the CTU-13 result table above. The uploaded earlier Kaggle run is explicitly
invalidated because it lacked input hashes, synthesized timestamps from row
order, and broadly mapped non-benign labels to attacks. The corrected run
recorded hashes for 228 mounted inputs and completed seeds 42–44 in about 3.45
hours, with a 3,000,000-row-per-file scan cap and a 20,000-row-per-group/class
sample cap. Fourteen files were flagged as possibly truncated. All reported
counts and medians therefore describe the scanned/sample support, not
necessarily full datasets.

At the nominal 1% FPR target, the corrected artifact medians still show very
low recall for CSE-CIC-IDS2018 and DAPT 2020 (Laplacian/ZZ figures: 0.310% /
0.205% and 0% / 0.058%, respectively) and effectively zero recall for
IoT-23 (0.0025% for its Isolation Forest median). CIC IoT 2023 is a
non-temporal family evaluation on its original train/validation/test roles;
the Laplacian median recall (40.111%) exceeded the exact ZZ simulator
(24.377%) in that run. These are exploratory summaries across three seeds and
scored file/family groups, not independent replications or confidence
intervals. CIC IoT chronological/delay evaluation was explicitly skipped for
missing wall-clock timestamps. DAPT identity/terms and CIC IoT, CSE-CIC-IDS2018
and Kaggle mirror terms remain unverified where noted in the run metadata.
No episode-delay, SOC/production, or quantum-hardware/advantage claim follows.

## Matched quantum/classical follow-up protocol

The existing `uc029/PROTOCOL.md` describes a prior five-seed benchmark on
UNSW/NetFlow data with random within-source splits. It is not evidence for
malware, attack-timeline, capture-held-out, or quantum-advantage claims in this
follow-up. Reuse its quantum ZZ-kernel and classical implementations only
after defining and freezing a shared evaluation adapter; do not rerun or
compare the old aggregate tables as if their splits matched the CTU-13 study.

For a valid comparison, choose the same capture/campaign-disjoint outer splits,
chronological benign fit/calibration/test windows, attack rows, feature
preprocessing fitted on the benign fit portion, and 8-dimensional PCA inputs
for the quantum kernel and every primary classical kernel/neighbour baseline.
Freeze those split manifests and inputs before tuning. Give each method the
same six pre-registered parameter configurations, same seeds and calibration
examples, and equal caps on CPU/GPU/simulator time and memory; report both
configuration count and consumed compute. Use the same threshold procedures
and target FPRs, with operating-point selection restricted to calibration
benign data. Score the untouched held-out campaigns and publish paired
per-split deltas, strict-FPR uncertainty, fit time, scoring throughput, and
simulation versus real-hardware status. Keep all-feature classical baselines
as explicitly secondary, non-feature-matched controls. The earlier
noise-free exact quantum simulation cannot establish a real quantum speed or
accuracy advantage.

## Required SOC/network-operator validation

No SOC or network-operator partner has reviewed these alerts. Before making an
operational-usefulness claim, recruit an authorized partner and run a blinded,
pre-registered review of sampled alert and non-alert windows with the detector
version, context, and analyst disposition recorded. Ask operators to define
acceptable false alerts per day and per monitored asset, what unit should be
deduplicated into an alert, minimum context needed to triage, acceptable
investigation time, and which outcomes count as actionable. Measure analyst
agreement, actionable-alert yield/precision, missed-incident reasons, median
triage time, duplicate/suppressed alert volume, and workload at each strict
operating point. Do not contact partners or infer those thresholds in this
experiment; operator input is a prerequisite, not a result.
