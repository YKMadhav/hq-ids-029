# Direction 1: can classical tricks fix cross-dataset transfer? (classical/transfer_fix.py, outputs classical/transfer/)
10 aligned features, 6 source->target pairs, 2 seeds, mean test AUC (logreg / XGB). Unlabeled-target methods use target features (transductive) but never target labels.
raw (baseline)      .588 / .475
zscore per-dataset  .542 / .544
quantile per-dataset.477 / .589
CORAL               .548 / .568
shape-only features .399 / .520
multi-source (2->1) .425 / .575   (XGB: ->UNSW .64, ->TON .35, ->CIC .73)
few labelled target flows (zscore + k labels from target, evaluated on held-out target flows):
 100 labels  .767 / .913
 1000 labels .793 / .973
Conclusion: unlabeled normalisation moves XGB from below chance to ~0.55-0.59 (pair-dependent, 0.29-0.78); only a small labelled sample from the target network restores usable detection.
Caveats: 2 seeds; fixed hyperparameters; transductive normalisation; few-label evaluation is within one target dataset (same testbed), so it measures adaptation, not generalisation to a third network.
