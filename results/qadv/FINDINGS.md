# Quantum-advantage search for UC-029 (UNSW-NB15, de-duplicated) - findings

> **Dated record, do not cite numbers from here.** Written by 2026-12-02. Many result files in this folder were replaced afterwards by reruns (2026-12-20 and 21), so figures below can differ from them. Current numbers are in `paper/paper.tex`.

Scope: exact classical simulation, 4-8 qubits, UNSW-NB15 training CSV de-duplicated. Code in `qadv/`, raw results in `results/qadv/`.
Hyperparameter grids were chosen with knowledge of the evaluation families, so every "best of grid" number is optimistic - for quantum and classical detectors alike.

## Item 1 - Geometric-difference gate (Huang et al. 2021), 600 training flows, 5 seeds
|   qubits |   bw |   g_C_to_Q_min |   g_Q_to_C_min |   g_classical_ref |   eff_rank_Kq |
|---------:|-----:|---------------:|---------------:|------------------:|--------------:|
|        4 |  0.5 |           3.54 |           2.22 |              2.51 |         26.84 |
|        4 |  1   |           4.58 |           3.1  |              2.51 |         42.88 |
|        8 |  0.5 |           2.59 |           2.4  |              2.19 |        287.16 |
|        8 |  1   |           3.06 |           3.39 |              2.19 |        387.57 |

sqrt(N) = 24.5 is the scale at which a kernel advantage becomes possible. Measured g(C->Q) = 2.6-4.6, close to the 2.2-2.5 between two *classical* RBF kernels. No room for a kernel advantage on this representation.

## Item 4 / 2 - Leave-one-family-out zero-day, benign-only training (10 seeds x 9 families)
AUC (higher better) and FPR at 95% TPR (lower better; the SOC metric):

| detector                                            |   auc |   fpr_at_95tpr |
|:----------------------------------------------------|------:|---------------:|
| kNN(k=10, 8d PCA)                                   | 0.881 |          0.339 |
| OCSVM-Laplacian(8d,gamma=10.0)                      | 0.88  |          0.371 |
| OCSVM-QuantumKernel(8q,bw=1.0)                      | 0.874 |          0.468 |
| OCSVM-RBF(8d,gamma=30.0)                            | 0.866 |          0.468 |
| IsolationForest                                     | 0.858 |          0.334 |
| Mahalanobis                                         | 0.842 |          0.433 |
| Autoencoder                                         | 0.731 |          0.699 |
| MPS-BornMachine(8d,chi=12)                          | 0.701 |          0.72  |
| OCSVM-ProductStateKernel(8q,no-entanglement,bw=1.0) | 0.572 |          0.797 |

Paired difference, quantum kernel (bw=1.0) minus classical, bootstrap over seeds:
- vs kNN on the same 8-d input: AUC -0.007 [-0.016, +0.001]; FPR@95TPR +0.129 [+0.094, +0.173] (quantum worse).
- vs Laplacian-kernel OCSVM (gamma=10): AUC -0.006 [-0.016, +0.002]; FPR +0.097 (quantum worse).
- vs RBF-OCSVM (gamma=30): AUC +0.008 [-0.001, +0.017]; FPR -0.000 [-0.036, +0.046] (tie).
- vs Isolation Forest (39-d): AUC +0.016 [+0.005, +0.025]; FPR +0.134 (higher AUC, much worse FPR).
- vs the same circuit without entanglement: AUC +0.303; FPR -0.329 (entanglement matters for this kernel, but a local classical kernel recovers the same performance).

A first look suggested the quantum kernel was best (AUC 0.874 vs RBF 0.70-0.78); that was an artefact of an RBF grid whose best value sat at the grid edge. Extending the classical grid removed the gap. The tensor-network Born machine (AUC 0.70) was weaker than simple distance methods in this untuned configuration (8 bins, chi 6-12, 250 steps).

## Item 3 - Few-shot detection of a new family (6 repetitions, hyperparameters fixed before testing)
AUC by number k of labelled attack examples:

| model                 |     1 |     5 |    20 |   100 |
|:----------------------|------:|------:|------:|------:|
| LogReg(8d)            | 0.744 | 0.886 | 0.935 | 0.944 |
| QuantumKernelSVM(8q)  | 0.684 | 0.803 | 0.883 | 0.947 |
| RBF-SVM(8d,gamma=0.3) | 0.749 | 0.903 | 0.955 | 0.978 |
| RBF-SVM(8d,gamma=1)   | 0.703 | 0.847 | 0.918 | 0.97  |
| kNN(k=min(5,k))       | 0.55  | 0.747 | 0.867 | 0.952 |

FPR at 95% TPR:

| model                 |     1 |     5 |    20 |   100 |
|:----------------------|------:|------:|------:|------:|
| LogReg(8d)            | 0.745 | 0.453 | 0.239 | 0.174 |
| QuantumKernelSVM(8q)  | 0.832 | 0.758 | 0.628 | 0.209 |
| RBF-SVM(8d,gamma=0.3) | 0.694 | 0.41  | 0.224 | 0.057 |
| RBF-SVM(8d,gamma=1)   | 0.813 | 0.686 | 0.531 | 0.098 |
| kNN(k=min(5,k))       | 1     | 1     | 1     | 0.511 |

The quantum-kernel SVM is below the RBF-SVM at k = 1, 5, 20 and roughly equal at k = 100.

## Item 8 - Fault-tolerant cost of Grover signature search (resource model; assumptions mine)
Assumed: 2^30 signatures, ~1,100 logical qubits, ~1.3e8 T gates for ONE search. Surface-code model, superconducting error 4.9e-4: 1.2-1.8 million physical qubits and 6.2-7.5 hours per single query (two published logical-error fits). A classical hash lookup answers in microseconds. Oracle size and quantum-memory needs are my assumptions and the model is optimistic on time: order-of-magnitude "not competitive", not a measurement.

## Not tested
- Item 5 (drift) / temporal split: UNSW CSVs have no timestamps; CIC-IDS2017 needed.
- Items 6, 7, 9: need datasets not in the project.
- Variational circuits at scale, noisy hardware, more than 8 qubits.

## Conclusion
On classical flow features, with exact simulation up to 8 qubits, no quantum advantage appears in kernel geometry, zero-day detection or few-shot learning; every apparent win disappeared against a tuned classical control. This is a result about this data and these models, not a proof for all quantum methods.


## Replication and scaling checks
**CIC-IDS2017 sample (56,661 flows, 6 families: Bot, BruteForce, DoS, Infiltration, PortScan, WebAttack; 6 seeds), same protocol as Item 4:**

| detector                       |   auc |   fpr_at_95tpr |
|:-------------------------------|------:|---------------:|
| OCSVM-RBF(8d,gamma=10.0)       | 0.902 |          0.387 |
| OCSVM-Laplacian(8d,gamma=3.0)  | 0.897 |          0.391 |
| OCSVM-QuantumKernel(8q,bw=0.5) | 0.87  |          0.402 |
| IsolationForest                | 0.848 |          0.413 |
| kNN(k=10, 8d PCA)              | 0.847 |          0.413 |
| OCSVM-QuantumKernel(8q,bw=1.0) | 0.842 |          0.474 |
| Autoencoder                    | 0.816 |          0.417 |
| MPS-BornMachine(8d,chi=12)     | 0.706 |          0.577 |

The best quantum-kernel setting (AUC 0.870) is below a tuned RBF one-class SVM (0.902) on the same 8-d input, so the UNSW conclusion replicates on a second dataset. This file has no timestamps or day labels, so drift (Item 5) still cannot be tested.

**Item 1 at 12 qubits (500 flows, 3 seeds); sqrt(N) = 22.4:**

|   bw |   mean |   min |   max |
|-----:|-------:|------:|------:|
|  0.5 |   2.29 |  2.1  |  2.65 |
|  1   |   2.33 |  2.02 |  2.64 |

The geometric difference does not grow with qubit count (2.0-2.6 at 12 qubits vs 2.6-4.6 at 4-8), so there is no sign of a regime opening up as the circuit gets larger, within what exact simulation reaches.

## Measured post-quantum TLS 1.3 handshake sizes (OpenSSL 3.5.0, loopback)
`qadv/handshake_sizes.py`; raw rows in `results/qadv/handshake_sizes.csv`. A counting TCP proxy between `s_client` and `s_server` (tickets off), 3 repetitions per cell; byte counts are deterministic (standard deviation 0-1 byte). Requires an OpenSSL >= 3.5 build (set `OSSL` to its binary; the system 3.0.13 has no ML-KEM).

- First client flight: 217 B (X25519) vs 1,393 B (X25519MLKEM768), 6.4x; 1,745 B for ML-KEM-1024.
- Server flight with an ECDSA-P256 certificate: 781 B (X25519) vs 1,869 B (X25519MLKEM768); with ML-DSA-65: 10,231 B (13x the classical case).
- A size threshold on the first client flight separates PQ from classical key exchange perfectly **for one client implementation**. Real clients vary in extensions and padding; this is a protocol measurement, not an intrusion-detection result.
- The `first_s2c` column in the CSV is a socket read size (buffer artefact), not a message size; use `s2c` totals.

## CIC-PQC_OAV v1 (user-supplied, synthetic testbed): leave-one-scenario-out, normal-only training
`ml_features_and_labels.csv` + `scenario_manifest.csv` (join on ID after stripping `.pcap`); 40,010 sessions, 38,494 after exact-duplicate removal; 11 anomaly scenarios; 6 seeds; missing handshake fields set to 0 (missingness stays visible as a value). `raw_sessions.jsonl` was not available and is not needed. Same detectors and protocol as Item 4; the data are not committed (licence not stated; place them in `data/pqc_oav/`).

- Best classical detector: AUC 0.934 (Isolation Forest, 8-d PCA). Best quantum-kernel setting: 0.907; the setting that was best on UNSW (bandwidth 1.0) is the worst here, 0.810.
- Entanglement-free product-state kernel: 0.923, so entanglement is not needed on this data.
- 9 of 11 scenarios are separated almost perfectly (AUC >= 0.99) by some detector; hybrid-PKI (best AUC 0.64) and high-loss (0.70) stay near chance for every detector.
- Caveat: synthetic, scenario-structured data; this says little about real traffic. Normal sessions come from 10 fixed configurations, which makes one-class detection easy.
- Result: no quantum advantage here either.

## Item 2 follow-up: tuning the quantum-inspired MPS Born machine (`qadv/item2_mps_tuning.py`)
16 configurations (input dimension 4/8, 8/16 bins, bond dimension 6/16, 250/600 steps), 3 seeds, UNSW zero-day protocol. Best: AUC 0.714 (8-d, 16 bins, chi 16, 600 steps) vs 0.881 for kNN on the same 8-d input; 4-d inputs are worse (0.52-0.59). Tuning did not close the gap. Discretising each feature into bins before the tensor-network model likely discards the information distance-based methods use; a continuous-variable tensor-network model is untested.

## Direction 3 - QUBO feature selection: QAOA vs classical solvers (`qadv/qubo_featsel.py`, pre-registered in `qadv/QUBO_PREREGISTRATION.md`)
mRMR-style QUBO (relevance from mutual information, redundancy from |Spearman|, cardinality penalty), random feature subsets of
the de-duplicated UNSW sample, n = 10/14/18 binary variables, 8 instances per size, exact brute-force ground truth.
QAOA p=1,2,3 by exact statevector simulation (5 COBYLA restarts, 1000 shots) vs greedy, simulated annealing, tabu and random
sampling, the classical solvers given at least QAOA's wall-clock.

| n | method | found optimum (of 8) | mean P(opt) | approx. ratio | mean sample energy gap |
|--:|:--|--:|--:|--:|--:|
| 10 | QAOA p=2 / p=3 | 1.00 | 0.005 / 0.004 | 1.000 | 1.8 / 1.7 |
| 10 | Tabu / SA | 1.00 / 1.00 | 0.855 / 0.232 | 1.000 | 0.015 / 0.175 |
| 14 | QAOA p=2 | 0.75 | 0.001 | 0.999 | 3.6 |
| 14 | Tabu / SA | 1.00 / 1.00 | 0.754 / 0.184 | 1.000 | 0.020 / 0.222 |
| 18 | QAOA p=1 / 2 / 3 | 0.00 / 0.00 / 0.125 | 0.000 | 0.982 / 0.989 / 0.988 | 9.6 / 6.1 / 5.5 |
| 18 | Tabu / SA / Random | 1.00 / 1.00 / 1.00 | 0.761 / 0.057 / 0.000 | 1.000 | 0.013 / 0.481 / 22.6 |

Paired (QAOA minus SA) approximation ratio: QAOA wins 0 of 8 instances at every size and depth; the deficit grows with n
(p=2: -0.0000 at n=10, -0.0008 at 14, -0.0107 at 18; the n=18 bootstrap CI excludes 0). Subsets chosen by any solver give
the same XGBoost accuracy within 0.5 points (n=18: 0.918-0.922), so the QUBO optimum is not even the bottleneck.
Pre-registered success criterion NOT met. Cautions: (1) n <= 18 is the simulator ceiling, where plain random sampling already
finds the optimum (2^18 states), so this regime cannot reveal a quantum advantage either way; (2) QAOA wall-clock is simulator
time, which scales as 2^n and says nothing about hardware; (3) energies are looked up from a precomputed table for both sides.
What would be needed to test a real advantage: instances with n >> 30 where classical heuristics have a documented gap, which
exact simulation cannot reach, and a hardware or tensor-network-QAOA run.

## Fuzzers diagnostic (`qadv/fuzzers_diagnostic.py`, UNSW 5k de-duplicated, XGBoost, 5 seeds; 531 Fuzzers, 1577 Normal)
- Fuzzers are NOT inherently hard: labelled Fuzzers-vs-Normal CV AUC = 0.947.
- Unseen Fuzzers (trained on Normal + all other attack families): AUC 0.893, but recall is only 0.31 at the 0.5 threshold.
  At a fixed 10% benign FPR, recall is 0.57. So much of the earlier "26-41% recall" is a fixed-threshold/calibration failure of
  models trained on other families, not an absence of signal. Adding labelled Fuzzers helps slowly: recall@10%FPR 0.57 (k=0),
  0.62 (5), 0.64 (20), 0.65 (50), 0.74 (265 = half of all Fuzzers); recall@0.5 0.31 -> 0.78 only with 265.
- Fuzzers look like Exploits on the testbed fields (median sttl 254 and ct_state_ttl 1 for both; Normal 31 and 0), so the
  family is flagged largely through the same TTL artifact the stump uses; versus Exploits the main differences are synack/tcprtt.
  Conclusion: report threshold-free metrics (AUC, recall at fixed FPR) for held-out families; accuracy at 0.5 overstates failure.
- Temporal split: NOT done. The only CIC-IDS2017 file available (56,661 flows) has no timestamp or day column and the sandbox
  cannot download the original (network blocked). Faking day labels from attack families would confound attack type with day.
  Needs CIC-IDS2017 `MachineLearningCVE` day files (Mon-Fri CSVs) or `TrafficLabelling` CSVs with Timestamp, uploaded by the owner.

## Day-wise temporal drift on CIC-IDS2017 (Monday-trained, benign-only; `qadv/item5_cic2017_days.py`, `item5_cic2017_grid.py`, `item5_cic2017_thursday.py`)
Data: owner-made private sample (`scripts/make_cic2017_sample.py` on TrafficLabelling; 284,616 flows, NOT committed - licence). Day = file name.
Within-day Timestamps are NOT used: this release has a 12h clock without AM/PM and day-first/month-first parsing is inconsistent (Tuesday parses as
April), so only a day-level split is reliable; intra-day ordering is not. Monday is benign-only. Train 2,000 Monday benign flows, 8-d PCA input
shared by all kernels; test Tue-Fri (3,000 benign + <=1,500 attacks per day). One-class detectors, nu=0.05.
- Benign drift is real and detector-independent: a domain classifier separates Monday benign from Tue/Wed/Thu/Fri benign at AUC 0.685/0.596/0.648/0.642,
  and benign false-alarm rate at a threshold fixed on held-out Monday benign (5% by construction) rises to ~7-16% on later days for every detector.
- First pass, one fixed setting each (10 seeds): quantum kernel (bw 0.5) had the best mean AUC over Tue-Fri (0.852 vs RBF 0.837, kNN 0.808, IForest 0.818).
- Fair grid (6 seeds, selection on TUESDAY, scored on Wed-Fri; `item5_cic2017_grid.csv`): mixed. Quantum minus best classical AUC: Wed -0.052 [-0.096,-0.022],
  Thu +0.059 [+0.031,+0.087], Fri +0.009 [-0.026,+0.038]; FPR@95%TPR worse for quantum on Wed (+0.207) and Fri (+0.109), better on Thu (-0.099).
- Thursday edge did NOT survive extending the classical grid past its edge (`item5_cic2017_thursday.csv`): best-of-grid Thursday AUC RBF gamma=0.1 = 0.932,
  Laplacian gamma=0.1 = 0.912, quantum bw=2 = 0.910. The earlier "quantum wins Thursday" was an artefact of an RBF/Laplacian grid whose lower edge was gamma=1.
  The same grid-edge artefact seen earlier on UNSW. Per attack label (Thursday: Brute Force/XSS/SQLi/Infiltration; Wednesday: four DoS types) the best classical
  kernel is >= the best quantum kernel on 7 of 9 labels; the exceptions are SQL injection (n=21) and Wed GoldenEye, both tiny/noisy. Wednesday DoS: Laplacian/RBF 0.94 vs quantum 0.90.
- The one persistent quantum-side difference: lower benign false-alarm rate at the Monday threshold (0.5-5.5 pts, significant Wed and Fri, 6 seeds). It was
  measured only on the original grid, depends on bandwidth choice (a calibration effect), and was not re-tested against the extended classical grid. Unconfirmed.
- Takeaway: the dominant effect is benign drift plus kernel-width sensitivity to the attack type (best gamma/bandwidth differs by day for every family).
  Result: no robust quantum advantage under temporal drift; the quantum kernel is competitive, not better.

## False-alarm-rate test under drift (pre-registered in the script docstring; `qadv/item5_cic2017_alarm_test.py`, 10 seeds)
Question: does the quantum kernel's lower benign alarm rate at a Monday-fixed threshold survive an EXTENDED classical grid and an equal-detection
comparison? Configs: quantum bw {.5,1,2}; RBF gamma {.1-30}; Laplacian {.1-10}; kNN k {5-50}; IsolationForest; Mahalanobis (8-d). Thresholds at the
.90/.95/.99 quantile of held-out Monday benign scores; per-day benign alarm rate and attack TPR. Criterion: a quantum config with a lower alarm rate than
every classical config whose TPR is within 0.02 of it, on >=2 of Wed/Thu/Fri, paired bootstrap CI excluding 0.
- Result: criterion NOT met. Relative to equal-or-better-detection classical configs the quantum kernel has HIGHER alarm rates on Wednesday (+0.004 to +0.016)
  and Thursday (+0.02 to +0.115, CIs exclude 0) and lower only on Friday (-0.01 to -0.07 vs kNN), i.e. 1 of 3 days.
- Mean over Wed-Fri at q=.95 (alarm / TPR): quantum bw=1 0.102/0.365, bw=2 0.101/0.436; kNN k=30 0.099/0.403; Laplacian gamma=.3 0.097/0.481;
  RBF gamma=1 0.117/0.676. Quantum configs are on or inside the classical Pareto front: the earlier lower alarm rate came from the quantum kernel being a
  more conservative detector (lower TPR), not a better-calibrated one. Lead refuted.
- Caveats: one dataset sample (private, 284k flows), 8-d PCA input, nu=0.05, bandwidths limited to {.5,1,2}; Thursday TPRs are low for every detector.

## Parameter-budget comparison (accuracy per trainable parameter) — pre-registered, qadv/PARAM_BUDGET_PREREGISTRATION.md
Official UNSW-NB15 train -> test, de-duplicated; 6,000 train flows/seed, 10 seeds, budgets 13/21/37/69/133/197 parameters; 4-qubit data re-uploading VQC vs RFF (trained readout only), trainable Fourier net, tanh MLP. Run as pre-registered.
- Pre-registered criterion (VQC beats best classical at >= 3 of 6 budgets, paired 95% CI > 0): **NOT met**. VQC beats the best classical model at 2 of 6 budgets (37 params: +0.021 AUC; 69 params: +0.008) and LOSES significantly at 133 (-0.007) and 197 (-0.016) parameters.
- **Post hoc control (labelled as such):** widening the classical grid (frequency scale {0.25..4}, lr {0.005..0.3}, validation-selected) erases both wins: VQC minus best classical = +0.011 (CI -0.001..+0.023) at 37 and +0.001 (-0.005..+0.007) at 69; 0 of 6 budgets with CI > 0, and the VQC is significantly worse at 13, 21, 133 and 197. Same pattern as the earlier UNSW and CIC grid-edge lessons: an apparent quantum win at a small budget disappears once the classical baseline is tuned as hard.
- Latency (CPU, per sample, one thread): classical 0.1-0.4 us vs simulated VQC 3.6-65 us (20-200x slower; a simulator cost, not a hardware claim).
- Caveats: the VQC grid (lr only, 40 epochs) was not widened symmetrically, so any residual VQC advantage would be if anything understated; only one circuit family tested; accuracy ceiling ~0.92 AUC for every model, set by the features.

## QKD link telemetry (simulated) — pre-registered, qadv/QKD_PREREGISTRATION.md
Decoy-state BB84 window statistics with real binomial shot noise, four attack types (intercept-resend, graded blinding, PNS, time-shift), 8 features, 10 seeds. Data are classical aggregates; this is NOT raw quantum-state data and the simulator is my design (a circularity risk in both directions).
- T1 in-distribution: all models 0.98-0.99 AUC except logistic regression (0.88). Best quantum (quantum-kernel SVM 0.9893) is **slightly below** tuned RBF-SVM (0.9903), CI of the paired difference -0.0015..-0.0005.
- T2 leave-one-attack-out zero-day: quantum-kernel SVM 0.886 vs RBF-SVM 0.868, difference +0.0175 with CI -0.022..+0.057 (n=10): **not significant**. Criterion (both tasks, CI > 0) not met.
- Per held-out attack (AUC, quantum-kernel / RBF / RF / VQC): blinding 0.983/0.990/0.759/0.917; intercept 0.998/1.000/0.994/0.926; PNS 0.683/0.657/0.792/0.568; time-shift 0.879/0.827/0.781/0.925. The only held-out attack where a quantum model is clearly ahead of the tuned RBF-SVM is time-shift (VQC +0.10, kernel +0.05); on PNS the random forest wins, on blinding and intercept the RBF-SVM does. Linear models score below chance on unseen attacks (overall 0.43). T2 is high variance; no claim beyond "no demonstrated advantage".
- Whether raw quantum states (tomography-level data) behave differently remains untested.

## Supervised temporal split on CIC-IDS2017 (rolling origin) — qadv/item6_cic2017_supervised_temporal.py
Train on benign+attack flows from all EARLIER days only, test on Wed/Thu/Fri; 10 seeds; 1,500 benign + 750 attack flows per day; 8-d PCA input; RBF grid extended past its edge, quantum grid of equal size, both CV-selected on train days only. Private data, not committed (aggregate results only).
- Mean AUC (Wed / Thu / Fri): quantum-kernel SVM 0.785 / 0.724 / 0.874; tuned RBF-SVM 0.787 / 0.699 / 0.868; random forest 0.663 / 0.681 / 0.766; logistic regression 0.451 / 0.950 / 0.581.
- Quantum minus RBF paired differences: -0.002 (CI -0.096..+0.092), +0.025 (-0.114..+0.164), +0.006 (-0.018..+0.029): **statistically tied on every day**. Quantum beats the random forest on Wed and Fri (CI > 0) but not on Thu. Pre-registered criterion (quantum above BOTH RBF and RF on >= 2 of 3 days with CI > 0) **not met**.
- Logistic regression scores 0.950 on Thursday (better than every kernel model) and 0.451 on Wednesday (below chance): under temporal shift with unseen attack families the best model changes by day, so no single detector, quantum or classical, is robust. Fixed-recall FPR@95%TPR tells the same story.

## Quantum-state input: exact copy-complexity bounds — pre-registered, qadv/qstate/PREREGISTRATION.md
Task: decide clean vs attacked link from N copies of the received qubit (prior in the pre-registration). H(N) = Helstrom error (best over ALL quantum measurements, collective included); C(N) = best Bayes error over non-adaptive single-copy projective strategies (8 in-plane axes, any allocation). Quadrature is exact to ~1e-7 (doubling the grid changes nothing).
| N | H(N) | C(N) | gap C-H | best trained VQC (L<=4) |
|---|---|---|---|---|
| 2 | 0.4273 | 0.4275 | 0.0001 | 0.4339 |
| 3 | 0.4002 | 0.4008 | 0.0006 | 0.4125 |
| 4 | 0.3780 | 0.3792 | 0.0013 | 0.4044 |
- Pre-registered bar (gap >= 0.005 at >= 2 of N=2,3,4, AND a shallow circuit below C(N)): **not met**, on both counts. The best classical strategy is simply "measure every copy in X" at every N tested. The trained shallow circuits (L<=4) are WORSE than that classical bound by 0.007-0.025.
- POST HOC scaling (`qadv/qstate/scaling.py`, classical search limited to <=2 axes for N>4): the gap grows roughly linearly: 0.0022 (N=5), 0.0032 (6), 0.0044 (7), 0.0055 (8). So collective measurements give a real but small information-theoretic edge that needs about 8 copies (an 8-qubit circuit realising the Helstrom measurement, far deeper than the shallow circuits tried) to reach 0.005 absolute (about 1.7% relative). Adaptive single-copy strategies were not evaluated and could shrink it.
- Hardware: not warranted by the pre-registered gate. A demonstration pipeline (`hw_run.py`, HARDWARE_GUIDE.md) exists; local simulation: ideal VQC 0.426 vs classical 0.421; noisy fake backend N=2: 0.434 vs 0.429, N=3: 0.413 vs 0.400 (classical not worse). CI about +/-0.012 at the default size.
- Caveat: the priors are my design (circularity); a different prior could change the gap, and a sensitivity sweep was not run.
- POST HOC, adaptive single-copy strategies (`qadv/qstate/adaptive.py`, exact dynamic programme over measurement histories, 8 in-plane axes, next axis may depend on earlier outcomes; quadrature grid 20x15x15, which reproduces the finer-grid Helstrom values to ~1e-5): the adaptive Bayes error equals the fixed-strategy value to 4-5 decimals for N = 2-6 (e.g. N=4: 0.37924 vs 0.37925; N=6: 0.34823 vs 0.34825). Adaptivity gives no gain here, so the quantum-vs-classical gaps stay 0.0001/0.0006/0.0013/0.0022/0.0032 for N = 2/3/4/5/6. The earlier caveat that adaptivity "could shrink the gap" is closed for N <= 6.

## Sensitivity sweep and confirmation (post hoc sweep + pre-registered confirmation, qadv/qstate/CONFIRMATION_PREREGISTRATION.md)
- Sweep (`sweep.py`, 576 settings: 3 attack types x misalignment x noise x attack strength; N = 2, 4, 6): the exact gap between the best FIXED single-copy strategy and Helstrom is < 0.005 in most settings but large for the 'rotate' attack with large angles in near-clean links (up to 0.019 at N=2, 0.037 at N=4, 0.041 at N=6). Dephasing/depolarising attacks stay <= 0.018. [selected maxima over 576 settings]
- Confirmation at S* (rotate f in [0.7, 1.0], delta <= 0.30, p <= 0.02), exact: 
  - fixed 24 axes: gap 0.018 / 0.026 / 0.030 (N=2/3/4)  -> (b) holds.
  - ADAPTIVE classical, 8 axes: gap 0.0031 / 0.0054 / 0.0066 -> (a) holds at 2 of 3 N.
  - trained VQC (L<=4) error 0.2286 / 0.1843 / 0.1542 vs best classical (adaptive 8 axes or fixed 24): better by only 0.0031 / 0.0040 / 0.0023 -> (c) FAILS (needs >= 0.005 at 2 of 3). Pre-registered verdict: advantage in principle (a, b), not realised by shallow circuits.
  - POST HOC extra check (`confirm_axes.py`): making the adaptive classical strategy finer (16 / 32 axes) shrinks the gap to 0.0006/0.0033/0.0050 and 0.0003/0.0023/0.0044 (N=2/3/4): below the 0.005 bar at every N for 32 axes, and the trained VQC (L=4, N=4: 0.1542) is no better than the 32-axis adaptive classical (0.1544). The large sweep gap was mostly a restriction artifact of fixed, coarse classical strategies.
- Net: no setting tested yields a quantum advantage above the 0.005 bar once the classical side is fully adaptive and fine-grained. Remaining untested: adaptive classical with even finer axes (the gap is still shrinking), other priors, N > 4 for S*.

## Final checks on quantum-state input (FINAL_PREREGISTRATION.md, HELDOUT_PREREGISTRATION.md)
1. **Continuum check at S*** (rotate f in [0.7,1.0], p <= 0.02): adaptive classical gap vs Helstrom with 8/16/32/64(/128) axes: N=2: 0.0031/0.0006/0.0003/0.0001/0.0001; N=3: 0.0054/0.0033/0.0023/0.0022; N=4: 0.0066/0.0050/0.0044/0.0042. Converged below 0.005 at every N: **S* has no advantage against a fine adaptive classical strategy**; the large fixed-strategy gap was an artifact.
2. **Other sweep settings (adaptive 32 axes, VQC L in {2,4})**: for the p <= 0.02 setting the picture is the same (gap 0.0002/0.0023/0.0043). For the NOISIER rotate settings (p up to 0.08 or 0.15) the gap persists: N=3: 0.0074-0.0125; N=4: 0.0134-0.0201. Shallow circuits (L <= 4) capture only part: wins of 0.0045-0.0075 at N=3, negative at N=4. Pre-registered rule (circuit wins by >= 0.005 at >= 2 of 3 N) NOT met for these selected settings.
3. **Larger N at S* (adaptive 16 axes = upper bound on classical error)**: gap <= 0.0069 (N=5), <= 0.0091 (N=6); true gaps are lower (16-axis values overstate by ~20% at N=4).
4. **Held-out confirmation (setting not in the sweep grid: rotate f in [0.5,0.9], delta <= 0.20, p <= 0.12), pre-registered, exact**:
   | N | Helstrom | adaptive classical (32 axes) | best VQC (L<=8) | VQC win |
   |---|---|---|---|---|
   | 2 | 0.2872 | 0.2874 | 0.2872 | 0.0002 |
   | 3 | 0.2456 | 0.2543 | 0.2456 (L=6) | 0.0087 |
   | 4 | 0.2153 | 0.2307 | 0.2176 (L=8) | 0.0131 |
   Criterion (VQC beats adaptive classical by >= 0.005 at BOTH N=3 and N=4): **MET**. N=3 gap with 64/128 classical axes: 0.0086/0.0086 (converged). So, in this simulated, designed family, collective/quantum processing of the received states beats the best adaptive single-copy classical strategy by about 1-1.5 error points (about 3-6% relative), using 3-4 qubits and 6-8 layers.
5. **Noise (post hoc)**: sampling-based simulation (`hw_run.py`, H3_L6, 6,000 instances/class x 8 shots): ideal circuit error 0.2467 (95% CI 0.2438-0.2499; exact 0.2456); with the noise model of IBM `FakeSherbrooke` the circuit error rises to 0.2796 (CI 0.2764-0.2829), WORSE than the noise-free adaptive classical 0.2542. The adaptive classical strategy was not run under noise; the simple fixed X-basis classical readout was, and degrades only from 0.3281 to 0.3397 (+0.012, vs +0.034 for the circuit), so a noisy adaptive classical strategy would plausibly stay near 0.26-0.27, still ahead of 0.2796 (an inference, not measured). **At this circuit depth, current noise erases the advantage.**
- Verdict: the one positive finding of this project is an exact, simulated, pre-registered-held-out advantage on quantum-state input in a prior of my own design, with small effect size; it is not realised on a noisy-device model and says nothing about packet-based IDS. Remaining untested: other attack families, fault-tolerant or error-mitigated execution, hardware.

## Real QKD telemetry with injected attacks (10 seeds)
Data: public rmnigm/qber-forecasting `datasets/data.csv` (184,850 frames -> 3,697 windows of 50). No LICENSE file -> not redistributed. Attacks are injected by us (hypothetical; ranges pre-registered in qadv/QKD_REAL_PREREGISTRATION.md).
Pre-registered criterion (quantum beats best classical, paired CI > 0 on BOTH T1 and T2): NOT MET.
- T1: VQC 0.979 vs random forest 0.998, diff -0.019, CI [-0.025, -0.013].
- T2 (leave-one-attack-out): VQC 0.838 vs RBF-SVM 0.726, diff +0.112, CI [+0.056, +0.168]; driven by held-out intercept-resend (VQC 0.94, others <=0.67); not better on decoy violation or blinding; quantum-kernel SVM worst (0.605).
Reading: a lead for real attack traces, not an advantage. No public real quantum-link attack data exists; sandbox reaches only GitHub/package registries.
Files: results/qadv/qkd_real_{0,5}.csv, qkd_real_summary.csv; paper section "Quantum-Native Inputs" (paper now 8 pages).
