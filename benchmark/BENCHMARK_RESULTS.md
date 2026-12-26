> **Historical snapshot.** Written from the first run; the result files in this folder were regenerated later, so some figures here differ from them. Current numbers and their limits are in `paper/paper.tex`.

# Three-source benchmark on the NetFlow-v2 samples (direction 1)
Scripts: `bcommon.py`, `run_benchmark.py` (stages e1, e2, e3); data tables in `results/`. Data: the user-run sampler outputs for NF-UNSW-NB15-v2, NF-ToN-IoT-v2 and NF-CSE-CIC-IDS2018-v2 (the sample CSVs are not committed: ~50 MB). 39 shared features; IPs, ports, labels excluded from model inputs; `log1p(|x|)` scaling as before.

## 0. What deduplication did (full-file counts, from the sampler reports)
Exact duplicates are judged on the 37 behavioural features only (IPs, ports excluded), so repeated scans or floods collapse. Label-conflicting rows removed: UNSW 32,579; CIC18 446,303; TON 0.

| family | UNSW full → distinct | TON full → distinct | CIC18 full → distinct |
|---|---|---|---|
| Analysis | 2,299 → 336 | – | – |
| Backdoor | 2,169 → 148 | 16,809 → 137 | – |
| Benign | 2,295,222 → 199,838 | 6,099,469 → 613,176 | 16,635,567 → 8,436,211 |
| Botnet | – | – | 143,097 → 472 |
| BruteForce | – | 1,153,323 → 182,637 | 120,912 → 14,720 |
| DDoS | – | 2,026,234 → 251,713 | 1,390,270 → 112,698 |
| DoS | 5,794 → 2,945 | 712,609 → 278,171 | 483,999 → 338,755 |
| Exploits | 31,551 → 21,622 | – | – |
| Fuzzers | 22,310 → 6,581 | – | – |
| Generic | 16,560 → 3,544 | – | – |
| Infiltration | – | – | 116,361 → 76,250 |
| MITM | – | 7,723 → 7,646 | – |
| Ransomware | – | 3,425 → 559 | – |
| Recon | 12,779 → 253 | 3,781,419 → 27,188 | – |
| Shellcode | 1,427 → 138 | – | – |
| Web | – | 3,139,485 → 1,116,717 | 3,502 → 215 |
| Worms | 164 → 39 | – | – |

Note: the realistic pools keep the natural mix of the DEDUPLICATED data, so their attack share (UNSW 15.3%, TON 75.6%, CIC18 6.0%) is not the real-world prevalence (full-file attack share: UNSW ~4%, TON 64%, CIC18 12%).

## 1. Can benign traffic alone identify the source dataset?
3-class XGBoost, 5-fold CV, 15,000 flows per source.

| subset | accuracy | macro AUC |
|---|---|---|
| benign | 0.9945 | 0.9997 |
| DoS | 1.0000 | 1.0000 |
| attack_all | 0.9982 | 1.0000 |

Benign flows only, after dropping the k most important features (3-fold CV):

| top features dropped | accuracy | macro AUC |
|---|---|---|
| 0 | 0.9945 | 0.9997 |
| 1 | 0.9942 | 0.9997 |
| 3 | 0.9842 | 0.9987 |
| 5 | 0.9829 | 0.9983 |
| 10 | 0.9824 | 0.9983 |
| 20 | 0.9765 | 0.9972 |

Pairwise (benign, 2-class): UNSW vs TON 0.9992; UNSW vs CIC18 0.9989; TON vs CIC18 0.9949. Top benign features by gain: SRC_TO_DST_AVG_THROUGHPUT .113, MIN_TTL .109, DNS_TTL_ANSWER .103, MAX_TTL .081, IN_BYTES .067, OUT_PKTS .059.

## 2. Label compatibility: does family F trained in source A detect family F in source B?
XGBoost, 2 seeds, AUC of F vs benign in B. `other` = mean AUC when A is trained on a different attack family instead (control); `all` = trained on all attacks of A; `in-source` = same-source held-out split.

| family | train → test | test flows | F→F | other families (mean / max) | all attacks | in-source |
|---|---|---|---|---|---|---|
| Backdoor | TON → UNSW | 148 | 0.604 | 0.507 / 0.850 | 0.643 | 0.999 |
| Backdoor | UNSW → TON | 137 | 0.739 | 0.664 / 0.751 | 0.494 | 1.000 |
| BruteForce | CIC18 → TON | 7,495 | 0.919 | 0.750 / 0.945 | 0.644 | 1.000 |
| BruteForce | TON → CIC18 | 6,055 | 0.531 | 0.563 / 0.851 | 0.372 | 0.999 |
| DDoS | CIC18 → TON | 7,967 | 0.745 | 0.660 / 0.873 | 0.557 | 1.000 |
| DDoS | TON → CIC18 | 14,371 | 0.498 | 0.366 / 0.753 | 0.233 | 0.998 |
| DoS | CIC18 → TON | 8,263 | 0.375 | 0.472 / 0.628 | 0.476 | 1.000 |
| DoS | CIC18 → UNSW | 2,945 | 0.629 | 0.638 / 0.808 | 0.238 | 1.000 |
| DoS | TON → CIC18 | 12,937 | 0.211 | 0.424 / 0.630 | 0.279 | 0.995 |
| DoS | TON → UNSW | 2,945 | 0.692 | 0.570 / 0.809 | 0.816 | 0.995 |
| DoS | UNSW → CIC18 | 12,937 | 0.277 | 0.719 / 0.915 | 0.379 | 0.995 |
| DoS | UNSW → TON | 8,263 | 0.189 | 0.480 / 0.739 | 0.294 | 0.996 |
| Recon | TON → UNSW | 253 | 0.604 | 0.463 / 0.757 | 0.486 | 0.970 |
| Recon | UNSW → TON | 6,217 | 0.591 | 0.649 / 0.787 | 0.466 | 0.999 |
| Web | CIC18 → TON | 21,124 | 0.614 | 0.538 / 0.644 | 0.620 | 1.000 |
| Web | TON → CIC18 | 215 | 0.257 | 0.471 / 0.858 | 0.290 | 0.988 |

Over 16 ordered pairs: mean F→F 0.530, mean control 0.558, difference -0.029 (Wilcoxon p = 0.90); F→F beats the control in 8/16 pairs and is below chance (<0.5) in 6/16.

## 3. Leave-one-source-out baseline on the target's realistic pool
Train on the other two sources' balanced pools (12,000 flows), add k labelled target flows (weight x10); half of the benign shots are held out to set the threshold at the 95th benign percentile (never trained on); k = 0 uses a benign sample of the training sources. 3 seeds. Test = target realistic pool.

| target | k | AUC xgb | AUC full | AUC classical | FPR xgb / full / classical | TPR xgb / full / classical |
|---|---|---|---|---|---|---|
| CIC18 | 0 | 0.397 | 0.577 | 0.571 | 0.227 / 0.337 / 0.347 | 0.037 / 0.359 / 0.370 |
| CIC18 | 100 | 0.926 | 0.806 | 0.832 | 0.102 / 0.043 / 0.091 | 0.871 / 0.315 / 0.516 |
| CIC18 | 1000 | 0.933 | 0.929 | 0.926 | 0.046 / 0.066 / 0.077 | 0.870 / 0.866 / 0.864 |
| TON | 0 | 0.590 | 0.565 | 0.562 | 0.273 / 0.390 / 0.388 | 0.362 / 0.399 / 0.407 |
| TON | 100 | 0.897 | 0.773 | 0.714 | 0.057 / 0.107 / 0.115 | 0.493 / 0.198 / 0.215 |
| TON | 1000 | 0.958 | 0.868 | 0.852 | 0.045 / 0.051 / 0.075 | 0.638 / 0.345 / 0.383 |
| UNSW | 0 | 0.604 | 0.536 | 0.590 | 0.039 / 0.142 / 0.123 | 0.102 / 0.159 / 0.128 |
| UNSW | 100 | 0.974 | 0.899 | 0.881 | 0.073 / 0.079 / 0.065 | 0.903 / 0.473 / 0.426 |
| UNSW | 1000 | 0.986 | 0.971 | 0.964 | 0.044 / 0.044 / 0.045 | 0.968 / 0.800 / 0.716 |

In-domain XGBoost reference (trained on the target's own balanced pool): CIC18 0.942, TON 0.98, UNSW 0.993.

Mean over the three targets:

| k | AUC xgb | AUC full | AUC classical | FPR xgb | FPR full | FPR classical |
|---|---|---|---|---|---|---|
| 0 | 0.530 | 0.560 | 0.574 | 0.180 | 0.290 | 0.286 |
| 100 | 0.932 | 0.826 | 0.809 | 0.077 | 0.076 | 0.091 |
| 1000 | 0.959 | 0.923 | 0.914 | 0.045 | 0.054 | 0.065 |

Paired over (target, seed), n = 9:
- k=0: xgb − full = -0.029 AUC, 6/9 wins, Wilcoxon p = 0.734
- k=0: full − classical = -0.015 AUC, 3/9 wins, Wilcoxon p = 0.910
- k=100: xgb − full = +0.106 AUC, 9/9 wins, Wilcoxon p = 0.004
- k=100: full − classical = +0.017 AUC, 6/9 wins, Wilcoxon p = 0.250
- k=1000: xgb − full = +0.037 AUC, 9/9 wins, Wilcoxon p = 0.004
- k=1000: full − classical = +0.008 AUC, 8/9 wins, Wilcoxon p = 0.055

(With n = 9 the smallest possible exact p is 0.0039; the 9 cells share three targets and are not independent.)

## Findings
1. **The source is readable from benign traffic alone.** 99.45% accuracy (macro AUC 0.9997); still 97.65% after deleting the 20 most important features. Any cross-source result is confounded by source identity, and a generator trained on the merged data would learn it.
2. **Unified family labels do not transfer in a family-specific way.** F→F AUC averages 0.530 against 0.558 for a different family as control (p = 0.90; 8/16 pairs better, 6/16 below chance). DoS is the worst case: 4 of 6 pairs are far below chance (0.19-0.38) although in-source AUC is ~1.0. Some signal exists for BruteForce CIC18→TON (0.919 vs control 0.750) and DDoS in both directions (+0.085, +0.132, but TON→CIC18 is itself at chance, 0.498). The DoS, Web and Backdoor merges should not be trusted without finer sub-labels.
3. **Leave-one-source-out without target labels is at chance.** Mean AUC 0.53 (XGB), 0.56 (Full), 0.57 (classical); XGB is below chance on CIC18 (0.397). The threshold set on other sources gives 18-29% FPR against a 5% target.
4. **A few labelled target flows fix it, and XGBoost benefits most.** k = 100: AUC 0.932 (XGB) vs 0.826 (Full) / 0.809 (classical). k = 1000: 0.959 vs 0.923 / 0.914. Thresholds set on held-out target benign flows give FPR 4.5-9% at a 5% target. XGB beats Full in 9/9 (target, seed) cells at k = 100 and 1000 (p = 0.004, the exact-test floor for n = 9).
5. **Hybrid vs parameter-matched classical layer:** +0.017 AUC at k = 100 (p = 0.25), +0.008 at k = 1000 (p = 0.055). Not distinguishable.

## Caveats and corrections
- A first run set the target threshold on benign shots the model had trained on; XGBoost then showed 21-35% FPR. That was a protocol bug, not a result. Fixed by holding half of the benign shots out for calibration; AUC values were unaffected; the discarded outputs are in `results/_discarded/`. At k = 100 only about 30 benign flows set the threshold, so FPR at k = 100 is noisy.
- The sampler misclassified `ICMP_IPV4_TYPE` as a metadata column, so deduplication used 37 features instead of 39 (rows differing only in that column were merged). Fixed in `data_prep/make_v3_samples.py`; the samples were not regenerated. The benchmark models use all 39 columns. Two exact-duplicate pairs remain in the CIC18 sample (floating-point hashing edge case), negligible.
- Samples, not full files; realistic-pool prevalence is that of the deduplicated data. After deduplication some arms are small: CIC18 Web 215, UNSW Backdoor 148, TON Backdoor 137, UNSW Recon 253, so family-level numbers for them are noisy.
- Compatibility test (e2) used lighter XGBoost (80 trees) and 2 seeds; leave-one-source-out (e3) used 3 seeds. Hybrids: 4 qubits, 8 epochs, untuned, noiseless simulation.
