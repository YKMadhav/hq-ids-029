# UC-029 results (5 seeds, 5 datasets; see PROTOCOL.md)

Regenerate: `python3 -m uc029.run 0 1 2 3 4` then `python3 uc029/analyse.py`.

## Target false-positive rate 1%

| detector | recall on unseen families % | achieved FPR % | AUC | precision at 1% prevalence % | precision at 0.1% prevalence % | flows/s |
|---|---|---|---|---|---|---|
| kNN (all inputs) | 47.6 | 1.31 | 0.904 | 27.3 | 4.1 | 62200 |
| kNN (8 inputs) | 38.7 | 1.22 | 0.904 | 24.0 | 3.5 | 262600 |
| OCSVM RBF | 38.3 | 1.24 | 0.816 | 24.0 | 3.4 | 835300 |
| OCSVM Laplacian | 38.3 | 1.17 | 0.873 | 24.0 | 3.4 | 212100 |
| Autoencoder | 37.2 | 1.19 | 0.859 | 23.3 | 3.4 | 3158800 |
| Mahalanobis | 35.9 | 1.16 | 0.841 | 22.1 | 3.2 | 346300 |
| No-entanglement kernel | 32.6 | 1.2 | 0.717 | 21.6 | 3.0 | 138300 |
| Quantum kernel | 30.1 | 1.22 | 0.849 | 20.1 | 2.7 | 10700 |
| Isolation forest | 20.9 | 1.09 | 0.853 | 15.9 | 2.0 | 95200 |
| MPS Born machine | 19.5 | 1.06 | 0.814 | 15.0 | 2.0 | 775500 |

Recall % by dataset:

| detector | NF3_BOT | NF3_CIC18 | NF3_TON | NF3_UNSW | UNSW_official |
|---|---|---|---|---|---|
| Autoencoder | 42.8 | 13.5 | 21.1 | 90.7 | 18.1 |
| Isolation forest | 28.9 | 13.4 | 15.7 | 40.3 | 6.0 |
| MPS Born machine | 45.8 | 5.2 | 4.0 | 35.8 | 6.8 |
| Mahalanobis | 32.3 | 17.4 | 16.5 | 100.0 | 13.2 |
| No-entanglement kernel | 53.3 | 15.6 | 17.7 | 60.8 | 15.6 |
| OCSVM Laplacian | 62.3 | 18.6 | 19.2 | 74.4 | 16.7 |
| OCSVM RBF | 58.3 | 18.5 | 20.6 | 74.9 | 19.3 |
| Quantum kernel | 59.3 | 17.8 | 13.7 | 45.2 | 14.8 |
| kNN (8 inputs) | 63.1 | 17.7 | 15.7 | 76.4 | 20.5 |
| kNN (all inputs) | 63.9 | 28.4 | 25.3 | 97.8 | 22.5 |

## Target false-positive rate 0.1%

| detector | recall on unseen families % | achieved FPR % | AUC | precision at 1% prevalence % | precision at 0.1% prevalence % | flows/s |
|---|---|---|---|---|---|---|
| Mahalanobis | 12.5 | 0.16 | 0.817 | 24.9 | 7.0 | 344200 |
| kNN (all inputs) | 10.2 | 0.15 | 0.904 | 38.8 | 11.0 | 61600 |
| kNN (8 inputs) | 9.2 | 0.13 | 0.901 | 38.0 | 11.6 | 243100 |
| OCSVM Laplacian | 8.8 | 0.12 | 0.784 | 30.8 | 8.3 | 616400 |
| OCSVM RBF | 8.8 | 0.13 | 0.737 | 35.4 | 7.3 | 1317000 |
| No-entanglement kernel | 7.3 | 0.14 | 0.682 | 30.2 | 6.5 | 214500 |
| Autoencoder | 7.2 | 0.17 | 0.85 | 29.9 | 8.8 | 3161300 |
| Quantum kernel | 6.6 | 0.13 | 0.855 | 28.6 | 5.3 | 10400 |
| MPS Born machine | 5.1 | 0.11 | 0.8 | 23.0 | 4.1 | 921800 |
| Isolation forest | 1.3 | 0.12 | 0.838 | 10.5 | 1.5 | 137700 |

Recall % by dataset:

| detector | NF3_BOT | NF3_CIC18 | NF3_TON | NF3_UNSW | UNSW_official |
|---|---|---|---|---|---|
| Autoencoder | 3.1 | 3.4 | 0.8 | 19.8 | 8.8 |
| Isolation forest | 3.0 | 0.2 | 0.1 | 3.0 | 0.2 |
| MPS Born machine | 15.9 | 1.5 | 0.2 | 6.8 | 1.2 |
| Mahalanobis | 3.0 | 2.4 | 0.1 | 51.7 | 5.2 |
| No-entanglement kernel | 19.1 | 3.5 | 2.7 | 9.1 | 1.9 |
| OCSVM Laplacian | 30.8 | 1.7 | 2.2 | 6.5 | 2.9 |
| OCSVM RBF | 22.5 | 3.0 | 7.2 | 7.9 | 3.5 |
| Quantum kernel | 18.9 | 3.1 | 1.6 | 6.6 | 3.0 |
| kNN (8 inputs) | 23.2 | 3.4 | 7.0 | 9.1 | 3.1 |
| kNN (all inputs) | 6.8 | 5.8 | 4.7 | 27.0 | 6.7 |

## What limits these results

- Exploratory: datasets and most detectors were used before. No pass-or-fail rule.
- Many chosen settings sit at the edge of the 6-setting grids (quantum bandwidth lowest, RBF gamma highest, k = 1). A wider grid for all kernel and neighbour detectors has not been run.
- NetFlow UNSW-NB15: the TTL fields alone place every attack outside the benign 99% range (median 254 against 31), so high recall there reflects the testbed.
- NetFlow sets use a random within-source split, not a time split. Kernel simulation is exact and noiseless. Throughput is single-thread on one cloud CPU machine.
- Precision is computed from recall and achieved FPR at the stated prevalence, not from resampled traffic.
- Malware, hardware and analyst workload are not covered.

## Sensitivity: wider grids, and TTL fields removed (added after the first results; 3 seeds)

Recall on unseen families %, mean over 5 datasets. 8 settings per kernel detector, 5 per neighbour detector.

| detector | all fields, FPR 0.1% | all fields, FPR 1% | no TTL, FPR 0.1% | no TTL, FPR 1% |
|---|---|---|---|---|
| kNN (all inputs) | 8.9 | 47.1 | 7.4 | 45.9 |
| OCSVM Laplacian | 7.5 | 40.2 | 9.3 | 40.7 |
| OCSVM RBF | 7.4 | 38.2 | 10.9 | 40.1 |
| kNN (8 inputs) | 7.2 | 37.9 | 10.8 | 39.5 |
| No-entanglement kernel | 5.5 | 35.9 | 7.3 | 37.5 |
| Quantum kernel | 6.4 | 32.2 | 7.7 | 32.4 |
