> **Historical snapshot.** Written from the first run; the result files in this folder were regenerated later, so some figures here differ from them. Current numbers and their limits are in `paper/paper.tex`.

# Direction 1: source-invariant representations (four NetFlow-v3 sources)

Script `run_invariant3.py`; results `results/v3_invariant.csv`, `results/v3_invariant_diag.csv`. Leave-one-source-out: train on 3 sources (12,000 flows), test on the 4th (balanced pool minus 300 benign reference flows), 5 seeds. All tables are generated from the CSVs.

Methods: `raw`; `dropM` removes the M most source-identifying features (ranking learnt on the training sources only); `benign_norm` scales each source by its own benign median/IQR (the target uses 300 labelled benign flows, so this is not label-free); `dann` is an MLP with a gradient-reversal source adversary; `mlp_no_adversary` is the same MLP without it. k=50 means 50 attack plus 50 benign target shots (weight 10).

## Target AUC, k=0

| Method | NF3_BOT | NF3_CIC18 | NF3_TON | NF3_UNSW | mean |
|---|---|---|---|---|---|
| benign_norm+drop10 | 0.799 | 0.618 | 0.645 | 0.458 | 0.630 |
| raw | 0.735 | 0.615 | 0.682 | 0.440 | 0.618 |
| drop5 | 0.755 | 0.602 | 0.671 | 0.381 | 0.602 |
| drop10 | 0.650 | 0.601 | 0.695 | 0.182 | 0.532 |
| mlp_no_adversary | 0.525 | 0.586 | 0.649 | 0.308 | 0.517 |
| drop20 | 0.642 | 0.517 | 0.634 | 0.174 | 0.492 |
| benign_norm | 0.457 | 0.480 | 0.659 | 0.351 | 0.486 |
| dann | 0.486 | 0.516 | 0.597 | 0.209 | 0.452 |

## Target AUC, k=50

| Method | NF3_BOT | NF3_CIC18 | NF3_TON | NF3_UNSW | mean |
|---|---|---|---|---|---|
| raw | 0.989 | 0.936 | 0.858 | 1.000 | 0.946 |
| benign_norm | 0.987 | 0.931 | 0.862 | 1.000 | 0.945 |
| benign_norm+drop10 | 0.988 | 0.930 | 0.863 | 1.000 | 0.945 |
| drop5 | 0.989 | 0.936 | 0.853 | 1.000 | 0.944 |
| drop10 | 0.986 | 0.937 | 0.854 | 1.000 | 0.944 |
| drop20 | 0.989 | 0.936 | 0.839 | 1.000 | 0.941 |

## Paired difference against `raw` (20 target-seed pairs, Wilcoxon, not corrected; pairs share sources so they are not independent)

| k | Method | Mean AUC diff | Wins | p |
|---|---|---|---|---|
| 0 | benign_norm | -0.132 | 3/20 | 0.0009 |
| 0 | benign_norm+drop10 | +0.012 | 10/20 | 0.9854 |
| 0 | dann | -0.166 | 0/20 | 0.0000 |
| 0 | drop10 | -0.086 | 5/20 | 0.0073 |
| 0 | drop20 | -0.126 | 2/20 | 0.0000 |
| 0 | drop5 | -0.016 | 7/20 | 0.2162 |
| 0 | mlp_no_adversary | -0.101 | 4/20 | 0.0049 |
| 50 | benign_norm | -0.001 | 10/20 | 0.4980 |
| 50 | benign_norm+drop10 | -0.001 | 7/20 | 0.2611 |
| 50 | drop10 | -0.002 | 11/20 | 0.2943 |
| 50 | drop20 | -0.005 | 10/20 | 0.1650 |
| 50 | drop5 | -0.001 | 7/20 | 0.2162 |

## Can the source still be read from benign flows? (4-way, 3-fold XGBoost, seed 0; chance 0.25)

| Representation | NF3_BOT | NF3_CIC18 | NF3_TON | NF3_UNSW | mean |
|---|---|---|---|---|---|
| benign_norm | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| dann | 0.960 | 0.955 | 0.961 | 0.965 | 0.960 |
| drop10 | 0.980 | 0.985 | 0.984 | 0.979 | 0.982 |
| drop20 | 0.974 | 0.974 | 0.966 | 0.969 | 0.970 |
| mlp_no_adversary | 0.961 | 0.961 | 0.965 | 0.966 | 0.963 |
| raw | 0.987 | 0.988 | 0.990 | 0.990 | 0.989 |

## Does dropping features cost attack signal? (in-domain AUC on the target's own data)

| Features | NF3_BOT | NF3_CIC18 | NF3_TON | NF3_UNSW |
|---|---|---|---|---|
| in_domain_drop0 | 1.000 | 0.964 | 0.968 | 1.000 |
| in_domain_drop10 | 1.000 | 0.964 | 0.968 | 1.000 |
| in_domain_drop20 | 1.000 | 0.963 | 0.965 | 1.000 |

## Findings

1. **No method improves zero-shot transfer.** Raw XGBoost averages 0.618. The only variant that is not worse is `benign_norm+drop10` (0.630, +0.012, 10/20 wins, p = 0.99), which is no improvement. `drop10`, `drop20`, `benign_norm`, the plain MLP and DANN are all worse, DANN by 0.166 AUC (0/20 wins).
2. **Source identity survives every method.** After dropping 20 features the source is still read at 97% from benign flows, in the DANN latent space at 95–97%, and after benign normalisation at 100%. The information is spread over many features, so removing the top few does not remove it.
3. **The adversary did not erase the source.** An XGBoost probe still identifies the source from the DANN latent space at about 96%, the same as the plain MLP. I did not tune the adversary, so this shows that a simple gradient-reversal setup does not work here, not that no method can.
4. **Dropping features does not hurt in-domain detection** (in-domain AUC unchanged to within 0.003 at 20 features dropped), which is why dropping is harmless once labels are available: at k=50 all variants are within 0.005 AUC of raw (no significant difference).
5. **Plain MLP < XGBoost at zero shot** (0.517 against 0.618), so the neural methods start from a weaker base.

## Caveats

- Three training sources only, so the adversary sees few domains.
- DANN got one setting (15 epochs, standard gradient-reversal schedule). A stronger adversary, more domains or per-class alignment could differ.
- `benign_norm` uses 300 labelled benign flows from the target. It is a cheap form of target access and still gave no gain.
- Test sets are balanced pools, whose family mix differs from the real traffic mix. AUC is unaffected by prevalence but not by family mix.
- Samples, noiseless, classical only. No quantum model was involved in this experiment.
