# No measurable quantum advantage in flow-based network intrusion detection under leakage-audited, cross-dataset evaluation

Branch: `classical-from-scratch`. Every number below comes from a script and CSV in this repository (`classical/`, `benchmark/`, `quantum/`); the file named in each section holds the full tables. Draft for supervision, not peer reviewed.

## Abstract

We rebuild a flow-based intrusion-detection evaluation from scratch on UNSW-NB15, TON_IoT, BoT-IoT and CSE-CIC-IDS2018 (official files and the NetFlow v2/v3 conversions), with explicit leakage controls, and ask whether a 4-qubit variational layer adds anything to a classical detector. (i) Headline accuracy is inflated by data quality: 40% of UNSW-NB15 rows are exact duplicates, TON_IoT labels follow attacker IP (an IP/port-only model scores 100%), and deduplicating the NetFlow v3 files removes 28-96% of flows. (ii) Tuned classical models saturate near 0.92 accuracy on a random split (0.83 on the official split); random splits overstate generalisation to unseen hosts by about 15 points. (iii) Detectors do not transfer across datasets even with an identical NetFlow schema: the source dataset can be read from benign flows alone at 99.6%, zero-shot AUC is 0.41-0.62, and removing an attack family from training changes nothing (0.608 against 0.615), so the failure is source shift, not novelty. Feature dropping, benign-referenced normalisation and a gradient-reversal adversary do not help. (iv) 50 attack plus 50 benign labelled target flows restore AUC to 0.98 (XGBoost), with false-positive rates close to target. (v) A 4-qubit variational layer ties parameter-matched classical controls (at most +0.005 AUC in 30-seed ablations; a +0.006-0.010 edge over a 12-parameter classical layer in few-shot tests disappears against a frozen random circuit or an MLP head), a quantum fidelity kernel matches an RBF-SVM, and XGBoost beats every hybrid. (vi) The trained circuit run on IBM `ibm_kingston` scores AUC 0.9179 against 0.9165 in exact simulation, so the negative result is not a simulation artifact. We find no evidence of quantum advantage in this setting.

## 1 Claims and evidence

| # | Claim | Evidence | Strength |
|---|---|---|---|
| 1 | Duplicates and shortcuts inflate headline accuracy | 102,950 duplicates in UNSW-NB15; IP/port-only model 100% on TON_IoT; label-shuffle AUC 0.50 | Strong |
| 2 | Random splits overstate generalisation | TON dst-IP held out: 0.85 accuracy (worst fold 0.53) against 0.996 random | Strong, one dataset |
| 3 | Detectors do not transfer across testbeds, even with one schema | 4-source LOSO AUC 0.41-0.62; source readable at 99.6% from benign flows | Strong |
| 4 | The failure is source shift, not attack novelty | Family removed from training: 0.608; family kept: 0.615 (p = 0.69) | Strong on these 4 sources |
| 5 | A few labelled target flows fix most of it | AUC 0.88 / 0.95 / 0.98 at 5 / 20 / 50 + 50 shots | Strong |
| 6 | Simple invariance fixes do not work | Drop-m features, benign normalisation, DANN: none beat raw; source stays readable (95-100%) | Moderate (one adversary setting) |
| 7 | The 4-qubit layer adds nothing measurable | Ablation, matched controls, kernels, sweep, 10-seed gap check, hardware run | Strong for this design; not a proof for all quantum models |
| 8 | XGBoost beats every hybrid | 16/16 pairs at 50 shots, Holm p = 0.002 | Strong |

## 2 Data and leakage controls

(`classical/README.md`, `benchmark/BENCHMARK_RESULTS.md`, `benchmark/NOVELTY_V3_RESULTS.md`)

- **UNSW-NB15 official** train and test pooled: 257,673 flows, then 152,825 after removing 102,950 exact duplicates and 1,898 label-conflicting rows.
- **TON_IoT network:** 211,043 flows; 93,726 distinct behaviours when IP and port are ignored. The labelling follows attacker IP range, so an IP/port-only model scores 100%.
- **NetFlow v2** (UNSW-NB15, TON_IoT, CSE-CIC-IDS2018): stratified samples under 28 MB, IP and port dropped, then deduplicated.
- **NetFlow v3** (UNSW-NB15, TON_IoT, BoT-IoT, CSE-CIC-IDS2018; 47 model features including 8 inter-arrival-time features), duplicates removed first on behavioural features with IPs, ports and timestamps excluded, then label-conflict groups dropped:

| Source | Flows | Distinct after dedup | Dropped as label conflicts | Benign before to after |
|---|---|---|---|---|
| UNSW-NB15 | 2,365,424 | 1,229,601 (52.0%) | 20,058 | 2,237,731 to 1,133,244 |
| ToN-IoT | 27,520,260 | 5,816,945 (21.1%) | 13,205,468 | 16,792,214 to 1,525,309 |
| BoT-IoT | 16,933,808 | 673,681 (4.0%) | 1,034,125 | 51,989 to 14,955 |
| CSE-CIC-IDS2018 | 20,115,529 | 14,499,446 (72.1%) | 905,599 | 17,514,626 to 13,685,621 |

Three CIC-IDS2018 attack types vanish entirely (FTP-BruteForce, SlowHTTPTest, Brute_Force_-XSS). The v3 files contain NaN in two byte-rate columns (4,762 UNSW and 1,312 BoT sample rows), set to 0. The v3 CSE-CIC-IDS2018 file has 15 fine-grained classes.

Other controls: stratified splits, scalers fit on training data only, asserted zero train-test overlap, label-shuffle AUC 0.50, single-feature AUC screen (UNSW MIN_TTL / MAX_TTL 0.98, CIC-IDS2018 DURATION_IN 0.94).

## 3 Classical baselines (`classical/*.md`)

- Ten model families, equal 10-trial random-search budget: tuning adds under 0.5 point. XGBoost is about 0.92 accuracy on a random split and 0.83 on the official split; five seeds give 0.9213 ± 0.0013.
- Stacking and voting ensembles give no gain. Unsupervised benign-only detectors reach AUC 0.59-0.81; 500 labels reach about 0.95.
- A fixed 0.5 threshold on the official split gives 25% false positives; a threshold calibrated on the source dataset to 1% gives about 24% on a new network.
- Grouped splits: holding out TON destination IPs gives 0.85 accuracy (worst fold 0.53) against 0.996 on a random split; holding out UNSW TCP flows gives 0.79.

## 4 Cross-dataset transfer and what fixes it

(`classical/NETFLOW_RESULTS.md`, `TRANSFER_FIX_RESULTS.md`, `benchmark/BENCHMARK_RESULTS.md`, `benchmark/NOVELTY_V3_RESULTS.md`, `benchmark/INVARIANT_V3_RESULTS.md`)

**Transfer fails with an identical schema.** On the three NetFlow v2 sources the zero-shot AUC of XGBoost is 0.41-0.56. Feature-importance ranks barely agree across datasets (Spearman 0.10-0.29); each testbed teaches its own shortcut (UNSW `MIN_TTL`, TON `MAX_TTL`, CIC-IDS2018 `DURATION_IN`).

**The source is readable from benign traffic.** From benign flows alone a classifier identifies the source at 99.45% (v2, three sources) and 99.57% (v3, four sources; 99.60% without the temporal features, 76.1% from the temporal features alone). A unified family label does not transfer family-specifically: mean AUC when the same family is the target is 0.530 against 0.558 for a different family (v2, p = 0.90).

**Novelty is not the cause.** Four v3 sources, 16 (family, target) pairs, family F removed from training and tested in a different source:

| XGBoost zero-shot AUC | Mean |
|---|---|
| F removed from training | 0.608 |
| F kept in the other sources' training data | 0.615 |
| Within-source detector that never saw F | 0.870 |

Removing the family changes nothing (p = 0.69), so a family seen elsewhere is still missed in a new network. Five of 16 pairs are below chance (Backdoor to UNSW 0.14, DDoS to CIC18 0.28).

**Invariance attempts fail.** Leave-one-source-out over four v3 sources, 5 seeds, zero-shot mean AUC: raw 0.618; benign-referenced normalisation plus drop-10 0.630 (not better, p = 0.99); drop-5 0.602; drop-10 0.532; drop-20 0.492; benign normalisation alone 0.487; plain MLP 0.517; DANN 0.452. The source remains readable in every representation (97% after dropping 20 features, 95-97% in the DANN latent space, 100% after benign normalisation). Dropping features does not cost in-domain accuracy, so the source signal is spread over many features.

**Labels fix it.** XGBoost with k attack and k benign target shots: AUC 0.88 (k = 5), 0.95 (k = 20), 0.98 (k = 50), with a 5.4-5.6% false-positive rate against a 5% target (threshold from 300 held-out target benign flows). In v2, 1,000 random target labels give AUC 0.978 with false-positive rate 0.010 at a 1% target. Uncertainty-based active labelling is worse than random. Label-free feature drift (mean KS) tracks AUC loss (Spearman -0.84), model confidence does not. Random-search evasion of tree models is low (at most 0.20 at 2.7x perturbation); a linear model is easy to evade (0.33-0.64).

## 5 Quantum evaluation

(`quantum/ABLATION_RESULTS.md`, `QUANTUM_RESULTS.md`, `benchmark/GAP_V3_RESULTS.md`, `quantum/HARDWARE_RESULT.md`)

**Setup.** An exact statevector simulator (4-8 qubits, validated against PennyLane to 4e-7). The hybrid is an encoder 39 (v2) or 47 (v3) to 16 to 4 with tanh x pi, RY angle embedding, RealAmplitudes (reps 2), Z-expectation readout and a linear head. Controls: Bypassed (no circuit), Frozen (random circuit), parameter-matched classical layer, MLP head. Quantum kernel against RBF-SVM and a random-Fourier-feature control.

**In-domain and v2 results.** 30-seed ablation on four datasets: Full against Bypassed at most +0.004 AUC; Full against Frozen no robust difference; Full against the parameter-matched layer at most +0.005. Sweeping to 8 qubits and 4 repetitions changes nothing. The quantum kernel is within 0.0034 AUC of the RBF-SVM (one significant loss). Few-label transfer: Full about equals the classical layer and XGBoost is higher by 0.025-0.040 AUC. Depolarising noise (0.001 / 0.01), readout error 0.03 and 1,024 shots leave AUC unchanged.

**Few-shot new-family detection, v2** (23 families, 3 datasets, k = 0, 5, 20, 50): XGBoost beats Full by 0.024-0.041 AUC (Holm p at most 0.006) and by about 0.10 recall at 5% false positives. Most UNSW and CIC18 families are separable by one raw feature (single-feature AUC at least 0.97), so their zero-shot scores reflect testbed artifacts; screening out such features changes almost nothing because the artifact is distributed.

**Few-shot, v3, 10-seed gap check.** Mean AUC over 16 pairs at 50 + 50 shots:

| Epochs | Full | Matched classical (12 params) | Frozen circuit | MLP head |
|---|---|---|---|---|
| 8 | 0.9301 | 0.9202 | 0.9266 | 0.9279 |
| 20 | 0.9441 | 0.9379 | 0.9428 | 0.9437 |

Full minus matched classical is +0.0099 (8 epochs, Holm p = 0.017) and +0.0062 (20 epochs). Full minus Frozen is +0.0035 and +0.0013, and Full minus MLP is +0.0022 and +0.0004, all with 95% intervals spanning zero. The earlier +0.020 gap (3 seeds) did not survive more seeds and stronger controls: the 12-parameter classical layer is simply the weakest arm. XGBoost, at 0.977, beats both hybrids in all 16 pairs (+0.049 and +0.068, Holm p = 0.002).

**Hardware.** One trained model (family DDoS held out, target ToN-IoT, 890 parameters) with its 4-qubit circuit executed on `ibm_kingston` (IBM Open Plan, 1,000 shots, 400 unseen flows, 125 s of QPU time):

| | Exact simulator | Ideal sampling | Noisy simulator | Hardware |
|---|---|---|---|---|
| AUC | 0.9165 | 0.9168 | 0.9187 | 0.9179 |
| Mean error of measured expectation values | 0 | 0.017 | 0.077 | 0.027 |

Hardware minus exact is +0.0014 (bootstrap 95% interval -0.0026 to +0.0054). The score correlation with the exact simulator is 0.9996.

## 6 Discussion

The quantum layer is the wrong place to look for gains in this task. Everything that moves the numbers is classical: removing duplicates (which lowers reported accuracy), choosing the split (random or grouped), and the availability of a few labelled flows from the new network. The testbed signal is spread across many features, so neither feature dropping nor a simple adversary removes it, and a synthetic generator trained on these datasets would likely reproduce it. The negative quantum result is strong for the tested design, 4-8 qubits, noiseless or lightly noisy circuits, tabular flow features and well-tuned tree baselines; it does not prove that no quantum model could help on other data or at other scales.

## 7 Limitations

- Simulation for training; hardware only for inference of one model on 400 flows, one device on one day.
- 4-8 qubits, one circuit family (RealAmplitudes), hybrids lightly tuned, one adversary setting for the invariance test.
- NetFlow data are samples; prevalence is not preserved and some families are small after deduplication (for example CIC18 Web 636 rows, UNSW Backdoor 3,476).
- 2-30 seeds depending on the experiment; with 5 seeds the exact-test floor is p = 0.0625. The 16 (family, target) pairs share four sources, so they are not independent.
- No timestamps in the v2 data, so no temporal split; v3 has timestamps but they were excluded from features.
- CSE-CIC-IDS2018 replaces CIC-IDS2017 in the NetFlow work. The v3 files' label-conflict removal is far heavier than in v2.
- The thresholds assume 300 labelled benign flows from the target network.
- Not done: a held-out source outside the four used here; synthetic data generation; per-class domain alignment.

## 8 Reproducibility

Scripts and result CSVs are in `classical/`, `benchmark/` and `quantum/` on branch `classical-from-scratch`. Samples of the NetFlow data are not committed (about 85 MB); `data_prep/make_v3_samples.py` rebuilds them from the UQ files. The hardware package (`quantum/hw_package/`) reruns the 400-circuit experiment.

## 9 References (verification status)

Confirmed on an opened page (title, authors, venue, year):
- Sharafaldin, Lashkari, Ghorbani, "Toward generating a new intrusion detection dataset and intrusion traffic characterization," ICISSP 2018, pp. 108-116.
- Booij, Chiscop, Meeuwissen, Moustafa, den Hartog, "ToN_IoT: The role of heterogeneity and the need for standardization of features and attack types in IoT network intrusion datasets," IEEE Internet of Things Journal 9(1):485-496, 2022, DOI 10.1109/JIOT.2021.3085194.
- Havlicek et al., "Supervised learning with quantum-enhanced feature spaces," Nature 567:209-212, 2019.
- Huang et al., "Power of data in quantum machine learning," Nature Communications 12, 2021.
- Schuld, Sweke, Meyer, "Effect of data encoding on the expressive power of variational quantum machine learning models," Phys. Rev. A 103, 032430 (2021).
- Sarhan, Layeghy, Portmann, "Towards a Standard Feature Set for Network Intrusion Detection System Datasets," Mobile Networks and Applications 27(1):357-370, 2022, DOI 10.1007/s11036-021-01843-0 (library catalogue record, no publisher page).
- Engelen, Rimmer, Joosen, "Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study," IEEE Security and Privacy Workshops 2021, DOI 10.1109/spw53761.2021.00009 (title, authors, DOI on an institutional record; pages 7-12 are from two other listings only).

Partly confirmed:
- Moustafa and Slay, "UNSW-NB15: a comprehensive data set for network intrusion detection systems," MilCIS 2015, IEEE Xplore document 7348942 (from the UNSW dataset page; pages and DOI not seen).
- Sarhan, Layeghy, Moustafa, Portmann, "NetFlow Datasets for Machine Learning-Based Network Intrusion Detection Systems," BDTA/WiCON 2020, Springer, chapter DOI 10.1007/978-3-030-72802-1_9 (from the UNSW page; chapter pages not stated).

Preprints (not peer reviewed): Luay, Layeghy, Hosseininoorbin, Sarhan, Moustafa, Portmann, "Temporal Analysis of NetFlow Datasets for Network Intrusion Detection Systems," arXiv 2503.04404, 2025 (the paper the UQ page asks users to cite for the v3 datasets); Hossain et al., arXiv 2605.04407; Pinto et al., arXiv 2412.14021.
