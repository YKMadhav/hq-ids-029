# NetFlow directions 1-4 (classical/netflow_directions.py; outputs classical/netflow_dir/)
Data: deduplicated stratified samples of NF-UNSW-NB15-v2, NF-ToN-IoT-v2, NF-CSE-CIC-IDS2018-v2; 39 shared features; XGB, 3 seeds unless stated.
## 1 Active labelling (one-shot selection of k target flows, retrain with source data; mean AUC over 6 pairs)
k=50 : diversity(kmeans centroids) .957, random .927, score-stratified .928, uncertain+diverse .890, uncertainty .624
k=100: diversity .966, random .959, stratified .957, uncertain+diverse .883, uncertainty .690
k=300: diversity .977, random .971, stratified .971, uncertain+diverse .890, uncertainty .800
Uncertainty sampling using the SOURCE model is far WORSE than random (shifted model's uncertainty picks outliers). Diversity is ahead of random in all 6 pairs at every k: clearly at k=50, by under .01 at k=100 and 300. (Corrected 2026-12-31: the selection code previously fell back to the first k pool flows on large pools.) 5/270 selections had a single class (reported as NaN).
## 2 Label-free drift monitoring (target mixed into source test data at fraction f; 6 pairs x 3 seeds)
Mean KS statistic of features vs source reference: Spearman -0.84 with AUC overall, -1.0 within every pair. Score-distribution KS: -0.65 overall, -1.0 within pair. Mean confidence: only +0.44 overall; confidence falls 0.97 -> 0.85 while AUC falls 0.99 -> 0.48 (the model stays confident while failing).
f=0: AUC .990, KS .015 ; f=.25: AUC .903, KS .064 ; f=.5: AUC .826, KS .126 ; f=1: AUC .475, KS .251.
## 3 Evasion robustness (random search, 100 candidates/flow, 4 of 20 controllable size/volume/timing features perturbed by up to eps in log1p units; fraction of detected attacks evaded)
eps=1.0 (about 2.7x multiplicative change): LogReg CIC18 .38 / TON .33 / UNSW .64; RF .004 / .14 / .02; XGB .046 / .20 / .04; XGB adversarially trained .00 / .12 / .007.
Upper bound on attacker power: perturbations ignore physical consistency between features (bytes vs packets vs rates), so real evasion is harder; but the search is only random, so a stronger attacker could do better.
## 4 Feature stability
Top gain feature: UNSW MIN_TTL .81, TON MAX_TTL .39, CIC18 DURATION_IN .75. Importance rank Spearman: UNSW-TON .29, UNSW-CIC18 .10, TON-CIC18 .17; top-10 overlap 4, 3, 2 of 10. Largest benign-vs-benign shifts are volume/throughput (KS up to .71) and TTL features (.37-.53).
Caveats: samples not full data; 3 seeds; one-shot (not sequential) active learning; random-search attacker; fixed hyperparameters.
