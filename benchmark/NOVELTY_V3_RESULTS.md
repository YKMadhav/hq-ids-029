> **Historical snapshot.** Written from the first run; the result files in this folder were regenerated later, so some figures here differ from them. Current numbers and their limits are in `paper/paper.tex`.

# Different-source novelty test on four NetFlow-v3 sources

Scripts: `bcommon3.py`, `run_novelty3.py` (stages `e1`, `nov`). Data: v3 samples made by `data_prep/make_v3_samples.py` (not committed, about 85 MB). Results: `results/v3_e1_source_id.csv`, `results/v3_novelty.csv`. Tables below are generated from those CSVs.

## Source identification (4 sources, 12,000 benign flows each, 5-fold XGBoost)

| Features | Accuracy | Macro AUC |
|---|---|---|
| all47 | 0.9957 | 0.9999 |
| without_temporal | 0.9960 | 0.9999 |
| temporal_only | 0.7615 | 0.9339 |
| attack_only | 0.9967 | 1.0000 |
| DoS_only | 0.9998 | 1.0000 |

## Per-pair AUC (mean of 3 seeds), family F held out of training, tested in a different source

| Family | Target | XGB novel k=0 | XGB seen-elsewhere k=0 | XGB within-source | XGB k=5 | XGB k=20 | XGB k=50 | Full k=0 | Classical k=0 | Full k=50 | Classical k=50 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Backdoor | NF3_TON | 0.618 | 0.570 | 0.411 | 0.957 | 0.987 | 0.996 | 0.756 | 0.751 | 0.991 | 0.955 |
| Backdoor | NF3_UNSW | 0.139 | 0.373 | 1.000 | 0.899 | 0.997 | 1.000 | 0.459 | 0.569 | 0.965 | 0.961 |
| BruteForce | NF3_CIC18 | 0.916 | 0.869 | 1.000 | 1.000 | 1.000 | 1.000 | 0.859 | 0.840 | 0.998 | 0.985 |
| BruteForce | NF3_TON | 0.730 | 0.710 | 0.881 | 0.924 | 0.969 | 0.980 | 0.869 | 0.886 | 0.929 | 0.926 |
| DDoS | NF3_BOT | 0.742 | 0.700 | 1.000 | 0.934 | 0.994 | 0.998 | 0.324 | 0.406 | 0.990 | 0.990 |
| DDoS | NF3_CIC18 | 0.281 | 0.228 | 0.997 | 0.885 | 0.997 | 1.000 | 0.620 | 0.427 | 0.972 | 0.950 |
| DDoS | NF3_TON | 0.794 | 0.799 | 0.901 | 0.825 | 0.880 | 0.918 | 0.685 | 0.727 | 0.873 | 0.865 |
| DoS | NF3_BOT | 0.607 | 0.691 | 1.000 | 0.929 | 0.982 | 0.998 | 0.262 | 0.394 | 0.983 | 0.984 |
| DoS | NF3_CIC18 | 0.801 | 0.814 | 0.859 | 0.973 | 0.997 | 0.999 | 0.647 | 0.507 | 0.983 | 0.868 |
| DoS | NF3_TON | 0.499 | 0.411 | 0.855 | 0.750 | 0.894 | 0.948 | 0.340 | 0.386 | 0.734 | 0.706 |
| DoS | NF3_UNSW | 0.385 | 0.400 | 1.000 | 0.848 | 0.996 | 1.000 | 0.490 | 0.613 | 0.969 | 0.961 |
| Recon | NF3_BOT | 0.819 | 0.871 | 0.988 | 0.904 | 0.946 | 0.975 | 0.835 | 0.760 | 0.945 | 0.947 |
| Recon | NF3_TON | 0.699 | 0.740 | 0.518 | 0.851 | 0.906 | 0.932 | 0.727 | 0.737 | 0.882 | 0.836 |
| Recon | NF3_UNSW | 0.411 | 0.398 | 1.000 | 0.965 | 0.998 | 1.000 | 0.418 | 0.624 | 0.995 | 0.986 |
| Web | NF3_CIC18 | 0.577 | 0.552 | 0.783 | 0.717 | 0.917 | 0.986 | 0.544 | 0.566 | 0.882 | 0.850 |
| Web | NF3_TON | 0.712 | 0.712 | 0.720 | 0.758 | 0.804 | 0.907 | 0.658 | 0.665 | 0.766 | 0.772 |
| **Mean** | | **0.608** | **0.615** | **0.870** | **0.882** | **0.954** | **0.977** | **0.593** | **0.616** | **0.929** | **0.909** |

## Paired tests over the 16 (family, target) pairs (Wilcoxon, Holm over these 5 tests)

| A - B | Mean AUC diff | A wins | Raw p | Holm p |
|---|---|---|---|---|
| XGB k=50 - Full k=50 | +0.049 | 16/16 | 0.0004 | 0.0022 |
| XGB k=50 - Classical k=50 | +0.068 | 16/16 | 0.0004 | 0.0022 |
| Full k=50 - Classical k=50 | +0.020 | 12/16 | 0.0031 | 0.0094 |
| Full k=0 - Classical k=0 | -0.023 | 5/16 | 0.2312 | 0.4624 |
| XGB seen-elsewhere k=0 - XGB novel k=0 | +0.007 | 7/16 | 0.6909 | 0.6909 |

## XGBoost operating point (threshold = 95th percentile of 300 held-out target benign flows)

| Shots k | TPR | FPR |
|---|---|---|
| 0 | 0.113 | 0.054 |
| 5 | 0.585 | 0.056 |
| 20 | 0.816 | 0.054 |
| 50 | 0.895 | 0.054 |

## Findings

1. Source identity is readable from benign flows alone (99.6%), with or without the 8 temporal features. The temporal features alone give 76% and add no separation beyond the other 39.
2. Removing family F from training changes nothing: XGBoost's zero-shot AUC is 0.608 when F is removed and 0.615 when F stays in the other sources' training data (p = 0.69). So the zero-shot failure is source shift, not novelty. A family that is seen elsewhere is still missed in a new network.
3. 5 of 16 pairs are below chance zero-shot, for example Backdoor to UNSW (0.14) and DDoS to CIC18 (0.28), which means a confident wrong direction.
4. A within-source detector that has never seen F reaches 0.87 on average, so most of the gap to a few-shot detector is the missing source, not the missing family.
5. Few labelled target flows fix most of it: XGBoost reaches 0.88 at 5+5 shots, 0.95 at 20+20 and 0.98 at 50+50.
6. XGBoost beats both hybrids at k=50 in 16/16 pairs. The Full hybrid is ahead of the parameter-matched classical layer at k=50 (+0.02 AUC, 12/16 pairs). That is the first time the circuit has beaten the matched control with a Holm-corrected p below 0.05, but it is small, 8 epochs, one 4-qubit design, 3 seeds, and 16 pairs that share sources, so I do not claim an advantage. At k=0 the two are indistinguishable.

## Caveats

- Samples, not full data. Some families are small after deduplication (CIC18 Web 636, UNSW Backdoor 3,476).
- Shots include benign flows (k family flows plus k benign flows). The 300 calibration benign flows are an assumption: a deployment would need to collect them.
- v3 has NaN in `SRC_TO_DST_SECOND_BYTES` and `DST_TO_SRC_SECOND_BYTES` (UNSW 4,762 rows, BoT 1,312 rows). I set them to 0.
- Deduplication removed far more than in v2: TON 27.5M to 5.8M flows (13.2M dropped as label conflicts), BoT benign 51,989 to 14,955. Families that vanish after deduplication: CIC18 FTP-BruteForce, SlowHTTPTest, Brute_Force_-XSS.
- The v3 CIC file has 15 fine-grained classes. My earlier statement that it has six coarse ones came from the UQ web page, not the file.
