# Pre-registration: QKD link telemetry attack detection (written before running)

Scope statement (read first): the simulated data are measurement-outcome STATISTICS of a decoy-state BB84 link (counts of clicks and errors per window). They are classical aggregates produced by sampling. This is "quantum-network telemetry", not raw quantum states. Expected outcome [Likely]: no quantum advantage, because a classical learner sees the same sufficient statistics. A positive result would be surprising; a negative one is informative about the telemetry route. Raw quantum-state data (tomography-level) is a separate, untested route.

Simulator (qadv/qkd_sim.py): per window of 200,000 pulses; signal mu=0.5, decoy nu=0.1; channel loss drifts (random walk, 4-12 dB), misalignment e_mis in [1%, 3%], dark count p_d in [5e-7, 5e-6]; counts are binomially sampled, so shot noise is real. Benign class = drift only.
Attacks: (A) intercept-resend, fraction f~U(0.15,1): adds 0.25 f error in both bases. (B) detector blinding: a fraction b~U(0.1,1) of clicks is forced independent of intensity (decoy gain pulled toward signal gain), error pulled toward 1%. (C) photon-number splitting: single-photon pulses partly blocked, multi-photon pass; shifts decoy/signal gain ratio and raises signal gain relative to expectation. (D) time-shift / efficiency mismatch: Z/X gain ratio shifts by 5-30% with small error rise. Attack strengths are drawn from ranges, including weak ones.
Features (8): log Q_mu, log Q_nu, Q_nu/Q_mu, E_Z, E_X, log(Q_Z/Q_X), double-click rate, E_nu.

Protocol: 10 seeds. Per seed: train 2,000 windows (50% benign), test 4,000. Two tasks:
 T1 in-distribution: all four attacks in train and test.
 T2 zero-day: leave-one-attack-out (train on benign + 3 attacks, test on benign + held-out attack), averaged over the four.
Models (fixed a priori, same 8 features): logistic regression; random forest; RBF-SVM with gamma, C chosen by 3-fold CV on a grid that is EXTENDED one step beyond the edge of the best value; tiny MLP (71 params); ZZ quantum-kernel SVM (bandwidth and C chosen by the same CV procedure, same grid size); 4-qubit data re-uploading VQC (69 params). 
Metrics: ROC-AUC, FPR at 95% TPR.
Success criterion for "quantum helps": in BOTH T1 and T2, the best quantum model (kernel SVM or VQC) has mean AUC above the best classical model, with paired-seed 95% CI (t, n=10) excluding zero. Anything else = no advantage. Not tuned after seeing results; changes are reported as post hoc.
