# UC-029: rare, novel intrusions at low false-alarm rates

Written before any result of this study existed. It records metrics and settings; it sets no pass-or-fail rule.
The datasets and most detectors were used in earlier work in this repository, so this is not a blind study.

- Training: benign flows only (at most 3000). A separate benign set sets the alarm threshold; a third is the benign test set.
- Data: UNSW-NB15 official partitions (train to test, de-duplicated) and the four NetFlow v3 samples (within-source random split).
- Novel attacks: attack families are split into 3 folds. A detector's setting is chosen on the families of 2 folds and
  scored on the third, using different attack rows for choosing and scoring.
- Operating points: false-positive rate (FPR) 1% and 0.1%, threshold from the calibration benign set.
- Reported: recall on unseen families (mean over families), achieved test FPR, AUC, precision and false alarms per million
  flows at attack prevalence 1% and 0.1% (computed from recall and achieved FPR), fit time, flows scored per second.
- Budget: every detector gets 6 settings.
- Quantum: one-class SVM with an exact (noiseless) 8-qubit ZZ fidelity kernel.
- Quantum-inspired (classical): matrix-product-state Born machine; the same kernel family without entanglement.
- Classical: on the same 8 PCA inputs, one-class SVM (RBF, Laplacian) and k-nearest neighbours; on all inputs,
  isolation forest, k-nearest neighbours, autoencoder, Mahalanobis distance.
- Seeds: 5 (resampling, initialisation).
- Not covered: malware, host or session splits, real hardware, analyst workload.
