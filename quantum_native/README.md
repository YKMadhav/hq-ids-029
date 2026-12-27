# Quantum-native telemetry subproject

**Status: exploratory, local, and reproducible.**

This subproject evaluates simulated decoy-state BB84 window statistics.
The input is an 8-column classical aggregate: gains, error rates, ratios and
double-click statistics. It is quantum-network telemetry, not raw quantum
states or a hardware QKD measurement.

The classical PQC TLS 1.3 capture
`data/real_traces/salrashid123_x25519mlkem768_go.cap` is **not** quantum-native
QKD data. It is a classical post-quantum key-exchange packet trace and is
excluded from this subproject.

The external real-QKD telemetry reference in `qadv/QKD_REAL_PREREGISTRATION.md`
is not redistributed and is not locally available, so it is not used.
This experiment therefore makes no claim about real QKD hardware or a
quantum advantage.
