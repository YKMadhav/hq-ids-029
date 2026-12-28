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

At implementation time, this worktree had the CTU-13 archive manifest and
provenance documentation but none of the ignored local archive or extracted
capture files under `datasets/raw/ctu13/`. Consequently no detector could be
fit or scored. `novel_detection/results/per_scenario.csv` records every
scenario, protocol, detector, and requested target FPR as
`unscorable_missing_local_capture`; it contains no fabricated metrics,
bootstrap intervals, or detection-delay values. Run the command above after
the authorized local captures are available to produce scored rows.

Self-supervised contrastive adaptation is not implemented: there is no local
capture available here to establish benign-only pretraining or a few-benign-shot
adaptation evaluation. The prior UC-029 result files remain unchanged. No claim
of unseen-attack detection or quantum advantage is made by this follow-up.
