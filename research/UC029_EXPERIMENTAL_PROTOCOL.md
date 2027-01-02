# Experimental protocol (proposed; not yet run)

> **Historical proposal.** "Not yet run" describes the date it was written.

Commit this, with any changes, before the first run.

- **Splits:** train and calibrate on earlier time, test on later; leave-family-out and leave-scenario-out. A random row split is never called zero-day.
- **Training:** benign only. Calibration benign sets thresholds. Test is used once.
- **Budget:** same number of settings per detector (8 for kernels, chosen on held-out families).
- **Detectors:** kNN, one-class SVM (RBF, Laplacian), isolation forest, autoencoder, Mahalanobis; no-entanglement kernel; fidelity kernel; MPS (binned, continuous), tree tensor network. Each on the same 8 inputs, and classical ones also on all inputs.
- **Metrics:** recall at FPR 1% and 0.1%; FPR at 95% recall; precision and false alerts per million at prevalence 1% and 0.1%; AUC and PR-AUC as secondary; detection delay (CTU-13); train time, memory, flows/s.
- **Seeds:** 10. **Intervals:** bootstrap over seeds and families, paired.
- **Report:** qubits, depth, shots, backend, bond dimension.
- **Wording:** "advantage" only if a quantum detector beats every tuned classical one on the same inputs with an interval excluding zero, on a held-out dataset. Tensor networks are classical.

| ID | Experiment | Data |
|---|---|---|
| E1 | Current UC-029 run with time-ordered splits | NetFlow v3 |
| E2 | TTL and other testbed fields removed | UNSW, NetFlow |
| E3 | Leave-botnet-family-out | CTU-13 |
| E4 | Train on one network, test on another (cross-dataset, not zero-day) | NetFlow v3 |
| E5 | Continuous vs binned tensor networks | held data, then CTU-13 |
| E6 | Small-sample curve, 50 to 3000 benign flows | all |
| E7 | Drift over time | NetFlow v3, CIC-IDS2017 corrected |
| E8 | Cost per flow | all |
