# Pre-registration: real QKD telemetry with injected attacks (written before running)

## Data (REAL, not generated)
Source: https://github.com/rmnigm/qber-forecasting, file `datasets/data.csv`, commit 13cacc50432d31125251a287dc749ee12cfbb6d1, SHA-256 b3779fd8cf7ecc230b07dc0922c456e11471e603e9a25902f0b16a67bfb5133f. The repository describes it as "research code ... on real experimental data" from a decoy-state QKD link (transmitter states mu, nu1, nu2). 184,850 frames x 8 columns (id, e_mu_current, e_mu_estimated, e_nu_1, e_nu_2, q_mu, q_nu1, q_nu2); 3,697 distinct block ids, median 50 consecutive frames each. The repository has no LICENSE file, so the data are NOT redistributed here (not committed; path passed on the command line); only aggregate results are published. The trace is benign (no labelled attacks) and shows real regime changes (e.g. signal gain q_mu falls from 0.57 to 0.44 for part of the recording).
Not real: the ATTACKS. No public labelled attack data on real QKD telemetry was found. Attack signatures are injected into real benign blocks (the same method as the MADQCI thesis code Miguellf02/quantum-network-analyzer, whose data are private). Their form and strength ranges are my design and are hypothetical.

## Units and splits
Window = a maximal run of consecutive rows with the same id (recorded order). Features (8), per-window medians: e_mu_current, e_nu_1, e_nu_2, log q_mu, log q_nu1, log q_nu2, q_nu1/q_mu, q_nu2/q_nu1. Chronological split: first 60% of windows = training period, last 40% = test period (real temporal drift between them is part of the task). Per seed: in each period a random half of windows stay benign, the other half are replaced by an injected-attack version of themselves (each real window used once).

## Injections (applied to the 8 features of a real window)
- intercept-resend, fraction f ~ U(0.01, 0.10): e_mu, e_nu_1, e_nu_2 += 0.25 f (gains unchanged).
- decoy-gain violation (PNS-like), a ~ U(0.03, 0.20): q_nu1, q_nu2 multiplied by (1 - a), q_mu unchanged (ratios and log gains recomputed).
- blinding-like, b ~ U(0.005, 0.15) [AMENDED before any model was run: the original U(0.1, 0.6) multiplied the real q_nu2 (~0.008) by >= 8 and was trivially detectable; the new range straddles the real drift regime in which q_nu2 reaches 0.06-0.27, so the attack can be confused with natural drift]: decoy gains moved toward q_mu, q_nu = (1-b) q_nu + b q_mu; QBERs moved toward 0.01, e = (1-b) e + b 0.01.

## Tasks, models, criterion (identical to QKD_PREREGISTRATION.md)
T1: train and test on all three attack types. T2: leave-one-attack-out (train on the other two, test on the held-out type), mean over the three. 10 seeds (seed = random choice of attacked windows, attack types and strengths). Models, same 8 features: LogReg, RandomForest, RBF-SVM (CV grid extended one step past the edge), tiny MLP (71 params), ZZ quantum-kernel SVM (equal-size CV grid), 4-qubit VQC (69 params). Metrics: ROC-AUC, FPR at 95% TPR.
"Quantum helps" iff in BOTH T1 and T2 the best quantum model has higher mean AUC than the best classical model with paired-seed 95% CI (t, n=10) excluding zero. Otherwise no demonstrated advantage. Post hoc changes will be labelled.
Known weakness: the attack strengths are chosen by me, and with a clean real background the task difficulty depends on them; a sensitivity check over strength ranges is post hoc.
