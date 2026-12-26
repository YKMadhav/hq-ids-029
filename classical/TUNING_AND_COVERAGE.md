# Tuning notes, model coverage, literature (no numbers borrowed)

## What tuning is
Models have *parameters* (learned from data, e.g. tree splits, weights) and *hyperparameters* (set before training, e.g. tree depth, learning rate, regularisation C). Tuning = searching hyperparameters to maximise a validation score.
Rules: (1) choose on a validation set, never the test set; (2) give every model the same budget (here 10 random-search trials on a 40k-flow official-training subsample, scored by validation AUC); (3) refit on official training rows and evaluate on the official test once; (4) report default vs tuned, so the gain from tuning is visible. Random search beats grid search when only a few hyperparameters matter.

The current committed tuning CSVs were made by an older script that pooled
official training and testing rows before the validation split. They are
historical and must be regenerated with the corrected script before they are
used in a paper. The corrected script labels its secondary, training-only
hold-out `A_train_internal` and its final evaluation `B_official`.
Files: `classical/tune.py`, `classical/tuning/best_params.json`, `classical/tuning/tuned_vs_default.csv`.

## Coverage of classical families (honest status)
| Family | Model | Status |
|---|---|---|
| Supervised, linear | Logistic regression | done, tuned |
| Supervised, tree | Decision tree, stump | done, tuned |
| Supervised, instance | kNN | done, tuned |
| Supervised, probabilistic | Gaussian NB | done, tuned |
| Supervised, neural | MLP | done, tuned |
| Ensemble bagging | RF, ExtraTrees | done, tuned |
| Ensemble boosting | AdaBoost, HistGB, XGBoost | done, tuned |
| Supervised, margin | SVM (RBF) | NOT run: O(n^2-n^3) on 100k+ rows; needs subsample or kernel approximation. Linear SVM ~ logreg. To do. |
| Supervised | LDA/QDA | NOT run: assumes Gaussian classes, features are heavy-tailed; low expected value. Cheap, can add. |
| Ensemble | LightGBM, CatBoost, stacking/voting | NOT run: near-duplicates of XGB/HistGB; stacking worth a later direction. |
| Unsupervised | Isolation Forest, One-Class SVM, k-means distance, GMM, PCA/autoencoder reconstruction | NOT run yet: they need a separate protocol (train on benign only, threshold on validation, report AUC) and answer a different question (novel attacks without labels). Next step. |
| Semi-supervised | label-propagation / few-label training | NOT run. |
| Deep sequence/graph | LSTM, CNN, GNN | NOT applicable to UNSW flow rows (no ordering, no graph); need raw PCAPs or timestamps. |

## Literature (read abstracts only; for context, not for borrowed numbers)
- Hossain et al., Assessing Generalisation Capability of ML Models for IDS, arXiv 2605.04407 (May 2026, preprint): UNSW-NB15 and TON_IoT, shared 7 features; same-dataset vs cross-dataset gap for RF/LR/NB.
- Pinto et al., Flow Exporter Impact on Intelligent IDS, arXiv 2412.14021 (Dec 2024, preprint): rebuilt UNSW-NB15 and CIC-IDS2017 from PCAPs; exporter choice changes results.
- Prior-shift preprint (arXiv 2612.00810) appeared in search, not fetched; unverified.
