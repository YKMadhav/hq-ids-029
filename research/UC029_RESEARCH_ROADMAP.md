# UC-029 roadmap

Question: at a fixed low false-alarm rate, do quantum or quantum-inspired detectors find unseen attacks that tuned classical detectors miss?

Current answer (exploratory): no. Recall at 1% FPR, wider grids: kNN 47.1, RBF one-class SVM 38.2, no-entanglement kernel 35.9, quantum kernel 32.2 (3 seeds, 5 datasets).

## Phases
1. **Close the measurement gaps** on data already held: time-ordered splits, confidence intervals, FPR at 95% recall, false alerts per million.
2. **External test:** CTU-13, leave-botnet-family-out, detection delay per scenario. Protocol committed before the first run.
3. **One new model question:** continuous-input MPS and tree tensor network (encodings as in Hohenfeld et al.) against the binned MPS, autoencoder, kNN.
4. **Write.** A negative result with a fair protocol.

Not planned: hardware runs, more qubits, variational circuits. Nothing so far gives a reason to expect gain, and hardware adds noise.

## Feasibility of quantum advantage
Low on these flow features: geometric difference far below sqrt(N), quantum kernel not above its classical controls, about 80 times slower than the RBF kernel in simulation (10.7k vs 835k flows/s; this is simulator cost, not hardware cost).

## Publication
Plausible venue types: workshop or an open-review journal that accepts negative results. Novelty over existing negative QML-IDS benchmarks must be shown by a literature review that has not been done.

## Literature (only what was opened or is in the paper)
| Title | Authors | Year | Venue | Data | Finding | Limit | Use |
|---|---|---|---|---|---|---|---|
| Power of data in quantum machine learning | Huang et al. | 2021 | Nature Communications (peer reviewed) | synthetic/image | geometric difference test | diagnostic, not proof | method |
| Pareto-optimal quantum kernel selection for unsupervised anomaly detection on real malware beaconing data | Micah et al. | 2026 | arXiv preprint | CTU-13 | kernel above one-class SVM on AUC | one baseline, no seeds, no FPR | closest prior work |
| Explaining Anomalies with Tensor Networks | Hohenfeld, Beuerle, Mounzer | 2025 | DOI 10.1109/QAI63978.2025.00033 | three non-network sets | competitive and explainable | not intrusion data | method |
| IoT-PRISM | Noura, Salman | 2026 | arXiv preprint | CICIoT2023 and others | corrected flow records | rule-derived labels | possible data |
| An empirical comparison of botnet detection methods | Garcia et al. | 2014 | Computers and Security | CTU-13 | dataset paper | old traffic | data |
