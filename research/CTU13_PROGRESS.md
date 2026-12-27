# CTU-13 study checkpoint

**Paused:** 2026-12-27 16:18 +05:30, at the user's request. No downloads or
model training/scoring are running.

## Completed

- `research/CTU13_PROTOCOL.md` defines the future-time, leave-one-family-out,
  and leave-one-scenario-out splits, models, 0.1% benign-only calibration,
  metrics, and the 0.2% achieved-FPR gate in at least 11 of 13 scenarios.
- The publisher's scenario README pages were checked for family names and
  detailed bidirectional file listings. The publisher overview states CC-BY
  2.0; see `data/CTU13_PROVENANCE.md` for the already-staged Scenario 42
  attribution and hash.
- Publisher listing sizes for the 13 `.binetflow` files sum to approximately
  2,604 MB (2.604 GB decimal); Scenario 42's 369 MB file is already staged, so
  approximately 2,235 MB remains. About 14 GiB was free on the local volume.

## Exact current state

- Branch: `ctu13-protocol-doc`, created from `origin/fix/direction-benchmarks`.
- Protocol commit: `4b9d6be1b4acd15e2293bff420bedf4d95057851`, pushed to
  `origin/ctu13-protocol-doc`.
- Only raw CTU-13 file present:
  `datasets/raw/ctu13/scenario42/capture20110810.binetflow`; raw data is
  ignored by Git. No other scenario was downloaded.
- Default-verified `curl` previously failed with error 60 because the publisher
  host presented a self-signed certificate in the chain. No TLS bypass was
  used. A later HEAD request was interrupted by the pause; it did not create a
  raw-data file.
- The prior single-scenario, 1%-target exploratory runner/results are preserved
  in `stash@{0}` on `ykmadhav-uc-029-direction-1-benchmark`. They are not the
  approved 0.1%-target, 13-scenario study and must not be reported as such.
  Inspect the stash before selectively recovering code; do not blindly apply it
  to this branch.
- No 13-scenario models were trained or scored. The last observed shell session
  completed; no download or model process remains running.

## Resume

1. Confirm connectivity and ordinary TLS verification to
   `https://mcfp.felk.cvut.cz/`; do not use insecure TLS flags. If verification
   still fails, stop before downloading and report the certificate-chain error.
2. Download only the 13 detailed bidirectional `.binetflow` files to
   `datasets/raw/ctu13/`, preserving publisher URLs, retrieval dates, byte
   sizes, and SHA-256 values in the manifest. Do not commit raw data.
3. Implement or selectively recover the runner, updating it to match
   `CTU13_PROTOCOL.md` exactly (in particular 0.1% thresholds and full-family
   isolation). Add split/leakage/isolation tests before any model execution.
4. Run tests, then run the three protocols on the verified files. Report
   per-scenario counts, timestamps, achieved FPR, recall, false alerts per
   million, and uncertainty. Keep the prior 1%-target experiment separate.

The next feasible non-synthetic evidence is the licensed, publisher-labeled
CTU-13 multi-scenario evaluation once the files can be retrieved with verified
TLS. The existing one-scenario result cannot establish held-out-family or
cross-scenario performance.
