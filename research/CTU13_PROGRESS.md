# CTU-13 study checkpoint

**Latest status (2026-12-28):** the TLS-blocked pause described below was later
superseded by a user-staged archive. All three primary seed-42 CTU-13
evaluations (future-time, leave-one-family-out, and leave-one-scenario-out)
are complete; raw data remains outside Git. Neither held-out protocol met the
11-of-13 FPR gate for any evaluated model. The current detailed checkpoint,
provenance, and results are in [`CTU13_RESUME_PROGRESS.md`](CTU13_RESUME_PROGRESS.md),
[`CTU13_OPERATIONAL_RESULTS.md`](CTU13_OPERATIONAL_RESULTS.md), and
[`CTU13_PROTOCOL.md`](CTU13_PROTOCOL.md). Result commits are pushed through
`fc72254`.

## Historical checkpoint (before the 2026-12-28 resume)

The TLS and one-scenario-only status below records the earlier blocked resume
attempt. It is retained as provenance history, not current execution guidance.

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

## Resume attempt: 2026-12-27 19:54 +05:30

- DNS resolved `mcfp.felk.cvut.cz` to `147.32.82.194`. A normal verified
  `curl -Iv https://mcfp.felk.cvut.cz/` again failed with curl error 60:
  `self-signed certificate in certificate chain`.
- OpenSSL verification with hostname checking and the configured CA bundle
  (`/opt/anaconda3/ssl/cacert.pem`) returned verify code 19. The presented
  leaf certificate names `mcfp.felk.cvut.cz` and has validity
  2026-12-15 through 2026-12-31, but its issuer is a Fortinet CA,
  `FG2H0GT926910314`; the next certificate is that same self-signed Fortinet
  CA. This demonstrates an untrusted Fortinet certificate chain, consistent
  with TLS inspection or endpoint misconfiguration; the available evidence
  cannot establish which.
- `curl --ca-native -Iv` also returned error 60 and reported the same Conda CA
  bundle; no successful trust path was found. No insecure flag, unverified
  mirror, or certificate import was used.
- **Stopped:** no data was requested or downloaded and no models were run. The
  only CTU-13 raw file remains Scenario 42. The protocol and storage assessment
  remain unchanged.
- Safe remedies are for the network administrator to confirm the Fortinet
  inspection CA and provide it through an approved, trusted configuration, or
  for the publisher/network operator to restore a publicly verifiable chain.
  Do not trust/import the presented CA based only on this connection. Resume
  downloading only after ordinary verified TLS succeeds against the official
  publisher.

## Official backup check: 2026-12-27 19:56 +05:30

- The official Stratosphere IPS page
  (`https://www.stratosphereips.org/datasets-overview`) was accessible and
  explicitly lists
  `https://mega.nz/#F!vdRmBA6D!yMZXx74nnu8GjhdwSF54Sw` as the CTU-13 backup
  when its main repository is unavailable. The page also identifies the
  dataset as CC-BY 2.0.
- A normal verified `curl -IvL` request to the exact Mega URL failed before
  accessing a folder listing with error 60: `self-signed certificate in
  certificate chain`. OpenSSL hostname verification likewise returned code
  19. Mega's leaf certificate names `mega.nz`, valid 2026-12-07 through
  2026-12-31, but is issued by the same self-signed Fortinet CA,
  `FG2H0GT926910314`.
- **Stopped:** Mega listing could not be inspected and no file was requested
  or downloaded. No alternate mirror, TLS bypass, or CA import was used. The
  publisher lists about 2.235 GB of remaining detailed `.binetflow` files;
  the local volume had about 14 GiB free, but this does not resolve the TLS
  trust blocker.
- Resume only after the network administrator confirms an approved Fortinet
  trust configuration or the service/network operator restores a publicly
  verifiable certificate chain. Verify ordinary TLS for both the official
  publisher and the publisher-linked Mega backup before inspecting or
  downloading files.
