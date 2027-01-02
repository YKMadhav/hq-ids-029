# CTU-13 multi-scenario resume progress

> **Historical checkpoint.** The work described here is now on `main`; the branch and commit names are past ones.

Updated: 2026-12-28. Current work is on `ctu13-protocol-doc`. The validated
protocol implementation and fixes are committed through `9afd7b3`.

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
- Focused tests pass: `pytest -q tests/test_ctu13_benchmark.py
  tests/test_paper_numbers.py` (24 tests).

## Leave-one-family-out result (seed 42)

- All 13 scenarios were scored for all five models (65 rows); exact input hashes
  were verified. An independent seed-42 rerun reproduced every non-timing
  result field exactly. Fit/scoring time and derived throughput vary by run.
- No model met the achieved-FPR gate (FPR at most 0.2% in at least 11/13
  scenarios): 1-NN 6/13, logistic 8/13, Random Forest 4/13, RBF OCSVM 7/13,
  XGBoost 2/13. This is a negative operational result at the specified 0.1%
  calibration target.
- Macro recall across scenarios with Botnet test positives was 0.099 for
  1-NN, 0.358 for logistic, 0.744 for Random Forest, 0.013 for RBF OCSVM,
  and 0.700 for XGBoost. Median per-scenario FPR ranged from 0.137% (logistic)
  to 0.350% (XGBoost). Scenario 48 (Sogou) has no Botnet test positives:
  recall is unavailable there, while FPR remains scorable.
- The first completed fold run exposed a JSON serialization defect for
  unavailable family-level recall. It was fixed, regression-tested, committed,
  and the result report was regenerated from the completed score rows; the
  repeat run wrote a clean JSON report.
- Artifacts: `benchmark/results/ctu13_13_scenarios_leave_family_{detailed,summary,family_summary}.csv`
  and `_summary.json`; committed in `a7ae792`.

## Leave-one-scenario-out result (seed 42)

- All 13 held-out scenarios were scored for all five models (65 rows). An
  independent fixed-seed rerun reproduced every non-timing result field
  exactly; only fit/scoring time and derived throughput varied.
- No model met the 11/13 achieved-FPR gate: 1-NN 6/13, logistic 7/13, Random
  Forest 3/13, RBF OCSVM 6/13, XGBoost 5/13. Macro recall across scenarios
  with Botnet test positives was 0.091, 0.437, 0.741, 0.012, and 0.702 in the
  same model order. Scenario 48 again has no Botnet test positives, so recall
  is unavailable there, while its FPR is scorable.
- Artifacts: `benchmark/results/ctu13_13_scenarios_leave_scenario_{detailed,summary,family_summary}.csv`
  and `_summary.json`; committed in `fc72254`.

## Manuscript integration and final status

- `research/CTU13_OPERATIONAL_RESULTS.md` summarizes the protocol, gate,
  results, exact reproduction commands, and archive provenance limitation.
- `research/CTU13_PROTOCOL.md`, `paper/paper.tex`, and the generated
  CTU-13 operational table/macros now distinguish future-time, unseen-family,
  and held-scenario settings. The manuscript explicitly notes no held-out gate
  pass, single-network evidence, unavailable Scenario 48 recall, no defensible
  episode-based detection delay, and no quantum-advantage claim.
- `python scripts/generate_paper_numbers.py` and the focused tests pass
  (25 tests). IEEE and fallback LaTeX builds both complete without undefined
  references (18 and 20 pages respectively). The 18-page IEEE length was
  present before this integration and exceeds the usual conference limit; it
  remains separate publication cleanup.
- Raw CTU-13 data is outside Git. Future-time files were preserved unchanged.
- Do not infer cross-network generalization, analyst workload, or quantum
  advantage from this same-network labeled-flow study.
