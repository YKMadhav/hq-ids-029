---
title: "Do Bottleneck Hybrid Quantum Neural Networks Add Anything for Flow-Based Intrusion Detection? A Leakage-Audited, Cross-Dataset Negative Result"
---

**Author:** Khatwang Madhav Yippili  
**Affiliation:** Department of Mathematical Sciences and Computing, Sri Sathya Sai Institute of Higher Learning, Prasanthi Nilayam, Andhra Pradesh, India  
**Target:** IEEE Conference on Quantum Engineering / Cybersecurity (AQV Use Case UC-029)  
**Artifact repository:** `hq-ids-029` (this rewrite: branch `classical-from-scratch`)  
**Status:** draft for supervision, not peer reviewed. Every number comes from a script and CSV in the repository.

---

### Abstract

We ask whether a 4-qubit variational layer adds anything to a classical flow-based intrusion detector, and we rebuild the evaluation from scratch to find out, on UNSW-NB15, TON_IoT, BoT-IoT and CSE-CIC-IDS2018 (official files and the NetFlow v2/v3 conversions). Four findings. (i) Headline accuracy is inflated by data quality: 40% of UNSW-NB15 rows are exact duplicates, TON_IoT labels follow the attacker IP (an IP/port-only model scores 100%), and deduplicating the NetFlow v3 files removes 28-96% of flows. (ii) Tuned classical models saturate near 0.92 accuracy on a random split and 0.83 on the official split. (iii) Detectors do not transfer across testbeds, even with an identical NetFlow schema: the source dataset can be read from benign flows alone at 99.6%, zero-shot AUC is 0.41-0.62, and removing an attack family from training changes nothing (0.608 against 0.615), so the failure is source shift, not novelty. Fifty attack plus fifty benign labelled target flows restore AUC to 0.98. (iv) The 4-qubit layer ties parameter-matched classical controls (at most +0.005 AUC in 30-seed ablations; a +0.006-0.010 edge over a 12-parameter classical layer in few-shot tests vanishes against a frozen random circuit or an MLP head), a quantum fidelity kernel matches an RBF-SVM, XGBoost beats every hybrid, and the trained circuit run on IBM `ibm_kingston` scores AUC 0.9179 against 0.9165 in exact simulation. We find no evidence of quantum advantage in this setting. Several claims of an earlier draft (a lower false-positive rate, a +0.80% edge at d = 4, 46.6% readout-drift recovery) are withdrawn; Appendix A says why.

**Keywords:** quantum machine learning, network intrusion detection, variational quantum circuits, ablation, data leakage, cross-dataset generalisation, UNSW-NB15, NetFlow.

---

## I. Introduction

Security operations centres (SOCs) live with alert fatigue: a one or two point rise in false-positive rate means thousands of extra alerts a day. Quantum machine learning (QML) is often proposed as a way to separate hard traffic better, by mapping flow features into a high-dimensional Hilbert space with a parameterised circuit. Papers in this area tend to report a small gain on one random split of one public dataset. Four weaknesses make such gains hard to trust:

1. **Leakage and shortcuts.** Duplicate rows, row identifiers, testbed artefacts and scalers fitted before the split let a model score well without detecting attacks.
2. **No matched classical control.** A gain is credited to the quantum circuit without a classical layer of the same size or a frozen random circuit to show that the circuit, rather than the surrounding network, is responsible.
3. **One dataset.** Success on one random split says little about a new network.
4. **Idealised hardware.** Results are usually noiseless simulation only.

This paper addresses all four. We audit the data first, measure how detectors fail across datasets and why, then test a 4-qubit hybrid against matched controls with enough seeds and corrected statistics, and finally run the trained circuit on real IBM hardware.

**Contributions.**
1. A leakage audit of UNSW-NB15, TON_IoT, BoT-IoT and CSE-CIC-IDS2018 with the effect of each correction measured (Section IV).
2. A cross-dataset study with an identical feature schema showing that the failure is source shift (the source is readable from benign traffic at 99.6%), not attack novelty, that simple invariance fixes fail, and that a few labelled target flows fix most of it (Section V).
3. A matched-control quantum evaluation (ablation, parameter-matched classical layer, kernels, qubit and depth sweep, noise, few-shot transfer, 10-seed gap check) that finds no advantage (Section VI).
4. A hardware check on `ibm_kingston` run inside the free Open Plan allowance (Section VI-D).
5. A list of claims from an earlier draft that this study could not reproduce (Appendix A).

---

## II. Related Work and Positioning

Datasets. UNSW-NB15 (Moustafa and Slay) and CIC-IDS2017 (Sharafaldin et al.) are standard benchmarks; Engelen et al. showed that CIC-IDS2017 contains labelling and construction errors, and Booij et al. describe TON_IoT and the need to standardise features and attack types across IoT network datasets. Sarhan et al. propose a common NetFlow feature set and convert several datasets to it, and Luay et al. add temporal features in the v3 conversions used here. Two recent preprints study generalisation across datasets (Hossain et al.) and the effect of the flow exporter (Pinto et al.); we use them as context only and take no numbers from them.

Quantum models. Havlicek et al. proposed quantum-enhanced feature spaces, Huang et al. showed that the power of data matters in QML and Schuld et al. analysed how data encoding limits the expressive power of variational models. Our controls follow from this line of work: a variational layer on a few encoded features should be compared with classical layers of equal capacity.

QML for intrusion detection. An earlier draft of this paper reviewed five QML-IDS works. Their bibliographic details could not be verified, so they are not cited here (Section IX lists the status of every reference). We make no claim of novelty relative to that literature.

---

## III. System Architecture

The hybrid follows the structure of the earlier draft. Raw flow features are log-scaled where skewed and normalised using statistics fitted on the training split only. A classical bottleneck encoder compresses them to four angles, a 4-qubit circuit transforms them, and a linear head classifies:

```
 flow features (39 in v2, 47 in v3)
   -> log1p + train-fitted normalisation
   -> encoder: Linear -> BatchNorm -> ReLU -> Linear (d -> 16 -> 4), z = pi * tanh(.)
   -> RY(z_i) angle embedding on 4 qubits
   -> RealAmplitudes ansatz (2 repetitions, CNOT chain), 12 trainable angles
   -> <Z_i>, i = 0..3  -> linear head (4 -> 2)
```

The full model has 890 trainable parameters in the v3 setting, of which 12 are in the circuit. Simulation is exact statevector arithmetic in PyTorch, validated against PennyLane (maximum difference 4e-7) and, for the hardware run, against the Qiskit circuit (2.6e-7).

**Controls.** *Bypassed:* the circuit is removed and the latent feeds the head directly. *Frozen:* a random circuit that is not trained. *Matched classical layer:* a 12-parameter classical layer with a cosine non-linearity in place of the circuit. *MLP head:* a larger classical non-linear layer. *Quantum kernel:* a fidelity kernel on the same latent against an RBF-SVM and a random-Fourier-feature control.

**Classical baselines.** Ten model families under an equal 10-trial random-search budget, including logistic regression, tree ensembles, XGBoost, SVMs, MLPs and unsupervised detectors.

---

## IV. Data and Leakage Audit

- **UNSW-NB15 official** train and test pooled: 257,673 flows, then 152,825 after removing 102,950 exact duplicates (40%) and 1,898 label-conflicting rows.
- **TON_IoT network:** 211,043 flows, 93,726 distinct behaviours when IP and port are ignored. Labels follow the attacker IP range, so an IP/port-only model scores 100%.
- **NetFlow v2** (UNSW-NB15, TON_IoT, CSE-CIC-IDS2018): stratified samples under 28 MB, IP and port dropped, then deduplicated.
- **NetFlow v3** (UNSW-NB15, TON_IoT, BoT-IoT, CSE-CIC-IDS2018; 47 model features including 8 inter-arrival-time features): duplicates removed first on behavioural features (IPs, ports and timestamps excluded), then label-conflict groups dropped.

| Source | Flows | Distinct after dedup | Dropped as label conflicts | Benign before to after |
|---|---|---|---|---|
| UNSW-NB15 | 2,365,424 | 1,229,601 (52.0%) | 20,058 | 2,237,731 to 1,133,244 |
| ToN-IoT | 27,520,260 | 5,816,945 (21.1%) | 13,205,468 | 16,792,214 to 1,525,309 |
| BoT-IoT | 16,933,808 | 673,681 (4.0%) | 1,034,125 | 51,989 to 14,955 |
| CSE-CIC-IDS2018 | 20,115,529 | 14,499,446 (72.1%) | 905,599 | 17,514,626 to 13,685,621 |

Three CSE-CIC-IDS2018 attack types vanish entirely after deduplication (FTP-BruteForce, SlowHTTPTest, Brute_Force_-XSS). Two byte-rate columns contain NaN in some v3 rows (4,762 UNSW and 1,312 BoT sample rows) and are set to 0.

Other controls: stratified splits, scalers fitted on training data only, asserted zero train-test overlap, label-shuffle AUC 0.50, and a single-feature AUC screen (UNSW `MIN_TTL`/`MAX_TTL` 0.98, CSE-CIC-IDS2018 `DURATION_IN` 0.94) that shows how large testbed artefacts are.

---

## V. Classical Results and Cross-Dataset Transfer

### A. Classical baselines
- Tuning adds under 0.5 point for every family. XGBoost scores about 0.92 accuracy on a random split and 0.83 on the official split (five seeds: 0.9213 ± 0.0013).
- Stacking and voting ensembles give no gain. Unsupervised benign-only detectors reach AUC 0.59-0.81; 500 labels reach about 0.95.
- A fixed 0.5 threshold on the official split gives 25% false positives; a threshold calibrated on the source dataset to 1% gives about 24% on a new network.
- Grouped splits: holding out TON_IoT destination IPs gives 0.85 accuracy (worst fold 0.53) against 0.996 on a random split; holding out UNSW TCP flows gives 0.79.

### B. Transfer fails with an identical schema
On the three NetFlow v2 sources the zero-shot AUC of XGBoost is 0.41-0.56. Feature-importance ranks barely agree (Spearman 0.10-0.29): each testbed teaches its own shortcut (UNSW `MIN_TTL`, TON `MAX_TTL`, CSE-CIC-IDS2018 `DURATION_IN`). From benign flows alone a classifier identifies the source at 99.45% (v2, three sources) and 99.57% (v3, four sources; 99.60% without temporal features, 76.1% from temporal features alone).

### C. Novelty is not the cause
Four v3 sources, 16 (family, target) pairs; family F is removed from training and tested in a different source.

| XGBoost zero-shot AUC | Mean |
|---|---|
| F removed from training | 0.608 |
| F kept in the other sources' training data | 0.615 |
| Within-source detector that never saw F | 0.870 |

Removing the family changes nothing (p = 0.69). Five of 16 pairs fall below chance (Backdoor to UNSW 0.14, DDoS to CIC18 0.28).

### D. Invariance attempts fail
Leave-one-source-out over four v3 sources, five seeds, zero-shot mean AUC: raw 0.618; benign-referenced normalisation plus dropping 10 features 0.630 (no better, p = 0.99); drop-5 0.602; drop-10 0.532; drop-20 0.492; benign normalisation alone 0.487; plain MLP 0.517; gradient-reversal adversary (DANN) 0.452. The source stays readable in every representation (95-100%). Dropping features does not cost in-domain accuracy, so the source signal is spread over many features.

### E. A few labels fix it
XGBoost with k attack and k benign target shots: AUC 0.88 (k = 5), 0.95 (k = 20), 0.98 (k = 50), with a 5.4-5.6% false-positive rate against a 5% target (threshold from 300 held-out target benign flows). In v2, 1,000 random target labels give AUC 0.978 and a false-positive rate of 0.010 at a 1% target. Uncertainty-based active labelling is worse than random. Label-free feature drift (mean KS) tracks AUC loss (Spearman -0.84); model confidence does not. Random-search evasion of tree models is low (at most 0.20 at 2.7x perturbation); a linear model is easy to evade (0.33-0.64).

---

## VI. Quantum Evaluation

### A. In-domain and v2 results
30-seed ablation on four datasets: Full against Bypassed at most +0.004 AUC; Full against Frozen no robust difference; Full against the parameter-matched layer at most +0.005. Sweeping to 8 qubits and 4 repetitions changes nothing. The quantum kernel is within 0.0034 AUC of the RBF-SVM (one significant loss). In few-label transfer, Full about equals the classical layer and XGBoost is higher by 0.025-0.040 AUC. Depolarising noise (0.001 / 0.01), readout error 0.03 and 1,024 shots leave AUC unchanged.

### B. Few-shot new-family detection (v2)
Twenty-three families on three datasets, k = 0, 5, 20, 50: XGBoost beats Full by 0.024-0.041 AUC (Holm p at most 0.006) and by about 0.10 recall at 5% false positives. Most UNSW and CIC18 families are separable by one raw feature (single-feature AUC at least 0.97), so their zero-shot scores reflect testbed artefacts; screening such features changes almost nothing.

### C. Few-shot, v3, 10-seed gap check
Mean AUC over 16 pairs at 50 + 50 shots:

| Epochs | Full | Matched classical (12 params) | Frozen circuit | MLP head |
|---|---|---|---|---|
| 8 | 0.9301 | 0.9202 | 0.9266 | 0.9279 |
| 20 | 0.9441 | 0.9379 | 0.9428 | 0.9437 |

Full minus matched classical is +0.0099 (8 epochs, Holm p = 0.017) and +0.0062 (20 epochs). Full minus Frozen is +0.0035 and +0.0013; Full minus MLP is +0.0022 and +0.0004, all with 95% intervals that include zero. An earlier +0.020 gap (3 seeds) did not survive more seeds and stronger controls: the 12-parameter classical layer is the weakest arm. XGBoost (0.977) beats both hybrids in all 16 pairs (+0.049 and +0.068, Holm p = 0.002).

### D. Hardware check on IBM `ibm_kingston`
One trained model (DDoS held out, target ToN-IoT, 890 parameters) had its 4-qubit circuit executed on `ibm_kingston` (IBM Open Plan, 1,000 shots, 400 unseen flows, 125 s of QPU time, no cost).

| | Exact simulator | Ideal sampling | Noisy simulator | Hardware |
|---|---|---|---|---|
| AUC | 0.9165 | 0.9168 | 0.9187 | 0.9179 |
| Mean error of expectation values | 0 | 0.017 | 0.077 | 0.027 |

Hardware minus exact is +0.0014 (bootstrap 95% interval -0.0026 to +0.0054); the score correlation with exact simulation is 0.9996. The circuit is shallow (depth 27, 6 two-qubit gates) and the head averages four measured values, so small errors barely move the score. This is a robustness check on inference for one model; it is not a test of advantage and no model was trained on hardware.

---

## VII. Discussion

The quantum layer is the wrong place to look for gains in this task. Everything that moves the numbers is classical: removing duplicates (which lowers reported accuracy), choosing the split, and the availability of a few labelled flows from the new network. For a SOC the practical reading is: expect a detector trained on another network to fail, measure false positives on your own benign traffic before trusting a threshold, and budget for labelling tens of flows. The testbed signal is spread across many features, so neither feature dropping nor a simple adversary removes it, and a synthetic generator trained on these datasets would likely reproduce it. The negative quantum result is strong for the tested design (4-8 qubits, noiseless or lightly noisy circuits, tabular flow features, well-tuned tree baselines); it does not show that no quantum model could help on other data or at other scales.

---

## VIII. Limitations

- Training is in simulation; hardware is used only for inference of one model on 400 flows, on one device on one day.
- 4-8 qubits, one circuit family (RealAmplitudes), lightly tuned hybrids, one adversary setting for the invariance test.
- NetFlow data are samples; prevalence is not preserved and some families are small after deduplication (for example CIC18 Web 636 rows, UNSW Backdoor 3,476).
- 2-30 seeds depending on the experiment; with five seeds the exact-test floor is p = 0.0625. The 16 (family, target) pairs share four sources and are not independent.
- v2 data have no timestamps, so no temporal split; v3 timestamps were excluded from features.
- CSE-CIC-IDS2018 replaces CIC-IDS2017 in the NetFlow work; label-conflict removal is far heavier in v3 than in v2.
- Thresholds assume 300 labelled benign flows from the target network.
- Inference latency was not re-measured; simulated circuit timings are not hardware latency.
- Not done: a held-out source outside the four used here; synthetic data generation; per-class domain alignment.

---

## IX. Conclusion and Future Work

On leakage-audited data with matched controls, a 4-qubit hybrid layer gives no measurable benefit over classical alternatives, XGBoost beats every hybrid, and the trained circuit behaves on real hardware as it does in simulation. The large effects are classical: data quality, split choice and source shift. Future work: a held-out source outside the four datasets; a stronger invariance attempt with more source domains; other quantum designs (more qubits, other encodings, kernels on raw features) judged against the same controls.

### References (verification status)

Confirmed on an opened page (title, authors, venue, year):

1. Sharafaldin, Lashkari, Ghorbani, "Toward generating a new intrusion detection dataset and intrusion traffic characterization," ICISSP 2018, pp. 108-116.
2. Booij, Chiscop, Meeuwissen, Moustafa, den Hartog, "ToN_IoT: The role of heterogeneity and the need for standardization of features and attack types in IoT network intrusion datasets," IEEE Internet of Things Journal 9(1):485-496, 2022, DOI 10.1109/JIOT.2021.3085194.
3. Havlicek et al., "Supervised learning with quantum-enhanced feature spaces," Nature 567:209-212, 2019.
4. Huang et al., "Power of data in quantum machine learning," Nature Communications 12, 2021.
5. Schuld, Sweke, Meyer, "Effect of data encoding on the expressive power of variational quantum machine learning models," Phys. Rev. A 103, 032430, 2021.
6. Sarhan, Layeghy, Portmann, "Towards a Standard Feature Set for Network Intrusion Detection System Datasets," Mobile Networks and Applications 27(1):357-370, 2022, DOI 10.1007/s11036-021-01843-0 (library catalogue record only).
7. Engelen, Rimmer, Joosen, "Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study," IEEE Security and Privacy Workshops, 2021, DOI 10.1109/spw53761.2021.00009 (pages 7-12 from two other listings only).

Partly confirmed (pages or DOI not seen):

8. Moustafa and Slay, "UNSW-NB15: a comprehensive data set for network intrusion detection systems," MilCIS 2015, IEEE Xplore document 7348942.
9. Sarhan, Layeghy, Moustafa, Portmann, "NetFlow Datasets for Machine Learning-Based Network Intrusion Detection Systems," BDTA/WiCON 2020, Springer, chapter DOI 10.1007/978-3-030-72802-1_9.

Preprints (not peer reviewed):

10. Luay, Layeghy, Hosseininoorbin, Sarhan, Moustafa, Portmann, "Temporal Analysis of NetFlow Datasets for Network Intrusion Detection Systems," arXiv 2503.04404, 2025.
11. Hossain et al., arXiv 2605.04407.
12. Pinto et al., arXiv 2412.14021.

Removed from the earlier draft because they could not be verified: Abreu et al. (QML-IDS), Chen et al. (hardware-constrained QML), Vishvaa et al. (Q-NIDS), Spadari et al., Kaissar et al.

---

## Appendix A. What changed from the earlier draft

The earlier draft used 5,000 sampled UNSW-NB15 flows, five seeds, and a 30-seed ablation. This rewrite uses the audited data above. The forensic audit on branch `claude/forensic-additions` reports that the sampled flows contained exact duplicates, so the earlier accuracies were optimistic.

| Earlier claim | Status | Reason |
|---|---|---|
| Hybrid VQC has the lowest false-positive rate among neural models (14.67% against 16.80%) | Withdrawn | The gap to the Bypassed control (16.05%) is smaller than the seed spread (±3.6 to ±4.2 points), five seeds, no significance test; not reproduced under the audited protocol |
| +0.80% accuracy advantage at d = 4 | Withdrawn | One run per dimension on 1,000 test flows, no interval; the 30-seed test at d = 4 shows no difference (p = 0.63) |
| M3 readout mitigation recovers 46.6% of drift | Not reproduced | Not re-run here; noise of 0.03 readout error left AUC unchanged, and hardware expectation error was 0.027 without mitigation |
| p = 0.6266 "formally proves" the classical bottleneck dominates | Reworded | A non-significant test shows no detected difference, not equivalence; the intervals and matched controls are what support the conclusion |
| "First unified 7-model benchmark" | Removed | Cannot be verified |
| XGBoost 94.52% accuracy | Not reproduced | Sampled flows contained duplicates; audited XGBoost scores about 0.92 (random split) and 0.83 (official split) |
| Circuit "depth 9" in the pipeline figure | Corrected | The text and code use two repetitions (12 parameters) |
| Five QML-IDS references | Removed | Bibliographic details unverified |
