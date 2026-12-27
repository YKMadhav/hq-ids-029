# CTU-13 multi-scenario resume progress

Paused checkpoint updated: 2026-12-27.

## Completed

- User pasted `CTU-13-Dataset.tar.bz2` (1,997,547,391 bytes) into
  `datasets/raw/ctu13/`.
- Archive SHA-256:
  `1f8daeca146131a368b432b2d8625de5e4429bce833f3e4cf4bea8312344ab7f`.
- Extracted 13 detailed `.binetflow` files, 2,728,325,603 bytes total,
  into `datasets/raw/ctu13/extracted/`; the PCAP and Biargus members were
  not extracted.
- Mapped captures 43-54 to scenario directories by the CTU-13 scenario
  numbering already recorded in `CTU13_PROTOCOL.md`.
- Scenario 42's existing staged file was retained because its SHA-256
  `be09f7f6a06beef0134152dc88bff85f0027db4affe07b3fbe956bbb49be5430`
  differs from the archive copy. The mismatch is documented; do not silently
  assume the copies are versions of the same flow file.
- Added `benchmark/ctu13_multi_scenario_benchmark.py` for chronological
  60/20/20 future-time, leave-one-family-out, and leave-one-scenario-out
  protocols.
- Focused CTU-13 tests pass: 7 passed.
- Completed one primary seed (`42`) across all 13 captures for the
  future-time within-scenario protocol at target benign FPR 0.001.
- Added aggregate CSV/JSON/summary outputs under `benchmark/results/`.

## Not completed

- The leave-one-family-out process exceeded 30 minutes of active computation
  without output and was stopped. It produced no family-hold-out result.
- Leave-one-scenario-out was not run.
- Cross-network/source generalization was not run.
- Detection delay and full analyst-workload estimates remain unavailable.

## Claim boundary

The future-time run establishes future-time performance within each capture
only. It does not establish unseen-family detection, scenario transfer,
cross-network generalization, or operational readiness. Low false-positive
performance must be checked against the protocol's 0.2% achieved-FPR gate
and target-recall requirements before any claim.
