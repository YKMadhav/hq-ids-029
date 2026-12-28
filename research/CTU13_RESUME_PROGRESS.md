# CTU-13 multi-scenario resume progress

Updated: 2026-12-28. Current work is on `ctu13-protocol-doc`, based at
`14f0b777eb2b8beb2888836ae69d1ee77d9e71ff`; new results are not yet generated.

## Data source and reconciliation

- The user-staged `datasets/raw/ctu13/CTU-13-Dataset.tar.bz2` is
  1,997,547,391 bytes, SHA-256
  `1f8daeca146131a368b432b2d8625de5e4429bce833f3e4cf4bea8312344ab7f`.
- Its 13 detailed bidirectional flow files, 2,728,325,603 bytes total, are
  extracted under `datasets/raw/ctu13/extracted/`; PCAP and Biargus members
  were not extracted. Raw data is ignored by Git.
- `data/ctu13_archive_manifest.json` records per-capture path, size, SHA-256,
  archive hash, attribution, license, and the unobserved archive-transfer
  timestamp. The official Stratosphere page explicitly lists the exact Mega
  URL as its CTU-13 backup; the archive itself was user-staged and its transfer
  transaction/checksum from the publisher were not independently observed.
- Scenario 42's archive copy (`d5fafadc...e0c106`) and the direct-download copy
  (`be09f7f6...be5430`) have the same size and line count but different byte
  order. Sorting both complete files bytewise yielded the same SHA-256
  `eeba5664ddebfb8243f9d507018d981f902bf04d40293be777428297e6715d12`,
  verifying identical row contents and duplicate multiplicities. The old
  direct-download file and existing future-time artifacts remain untouched.
  New family/scenario hold-out runs explicitly use the archive extraction for
  all 13 captures, avoiding mixed source versions.

## Protocol, code, and preflight

- `research/CTU13_PROTOCOL.md` records the 0.1% Normal-only calibration,
  frozen thresholds, and achieved-FPR gate: at most 0.2% in at least 11/13
  scenarios per model. It now also specifies tie-preserving chronological
  boundaries, shared deterministic supervised sampling, bounded Normal-only
  nearest-neighbor/OCSVM fitting, and reproduction commands.
- `benchmark/ctu13_holdout_benchmark.py` implements the separate family-held-
  out and scenario-held-out evaluations. Fold models are fit once per family
  or scenario fold, preprocessing vocabulary/scaling comes from fit rows only,
  input archive/file hashes are verified, and original future-time outputs are
  not regenerated.
- Data-only preflight found nonempty binary-labeled 60/20/20 periods in all
  captures. Scenario 48 has no Botnet rows in its final test period; its FPR
  remains scorable, but its recall must be reported unavailable.
- Before the current run, `pytest -q tests/test_ctu13_benchmark.py
  tests/test_paper_numbers.py` passed (22 tests). No model has been trained in
  this resumed turn yet.

## Next work

1. Run leave-one-family-out and leave-one-scenario-out at seed 42, in that
   order, saving new outputs without overwriting
   `ctu13_13_scenarios_future_time_*`.
2. Validate complete scenario/model matrices, the 11/13 gate, interval/metric
   output, and deterministic behavior. Commit/push each coherent milestone.
3. Only after completed outputs exist, update the report/manuscript and
   generated tables. Do not claim cross-network generalization, detection
   delay, analyst workload, or quantum advantage from this same-network
   labeled-flow study.
