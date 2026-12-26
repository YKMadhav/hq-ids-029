> **Historical snapshot.** Written from the first run; the result files in this folder were regenerated later, so some figures here differ from them. Current numbers and their limits are in `paper/paper.tex`.

# Direction 2: is the Full-hybrid gap over the matched classical layer real? (v3, 50+50 shots, 16 pairs, 10 seeds)

Script `run_gap3.py`; results `results/v3_gap.csv`. Same protocol as `NOVELTY_V3_RESULTS.md` (family removed from training, tested in another source, k=50 attack + 50 benign shots, weight 10, threshold from 300 held-out target benign flows), but 10 seeds, two training lengths and two extra controls. Parameter counts: Full 890, Classical 890, Frozen 878 (random circuit, not trained), MLP 926.

## Mean AUC over the 16 pairs

| Epochs | Full | Classical (matched) | Frozen circuit | MLP head |
|---|---|---|---|---|
| 8 | 0.9301 | 0.9202 | 0.9266 | 0.9279 |
| 20 | 0.9441 | 0.9379 | 0.9428 | 0.9437 |

## Paired differences (per-pair means, n = 16; bootstrap 95% CI over pairs; Wilcoxon; Holm within each epoch setting over these 5 tests)

| Epochs | A - B | Mean | 95% CI | A wins | Raw p | Holm p |
|---|---|---|---|---|---|---|
| 8 | full - classical | +0.0099 | [+0.0047, +0.0155] | 13/16 | 0.0034 | 0.0168 |
| 8 | full - frozen | +0.0035 | [-0.0006, +0.0088] | 8/16 | 0.4037 | 0.4037 |
| 8 | full - mlp | +0.0022 | [-0.0038, +0.0073] | 11/16 | 0.1591 | 0.3181 |
| 8 | frozen - classical | +0.0064 | [+0.0005, +0.0120] | 13/16 | 0.0290 | 0.1160 |
| 8 | mlp - classical | +0.0077 | [-0.0000, +0.0180] | 12/16 | 0.1046 | 0.3138 |
| 20 | full - classical | +0.0062 | [+0.0022, +0.0114] | 12/16 | 0.0076 | 0.0381 |
| 20 | full - frozen | +0.0013 | [-0.0011, +0.0036] | 12/16 | 0.1928 | 0.5754 |
| 20 | full - mlp | +0.0004 | [-0.0045, +0.0047] | 11/16 | 0.4954 | 0.5754 |
| 20 | frozen - classical | +0.0049 | [+0.0001, +0.0104] | 10/16 | 0.1439 | 0.5754 |
| 20 | mlp - classical | +0.0058 | [+0.0003, +0.0120] | 9/16 | 0.1754 | 0.5754 |

## Findings

1. **The gap shrank when I added seeds.** With 3 seeds it was +0.020 AUC. With 10 seeds it is +0.010 at 8 epochs and +0.006 at 20 epochs. The earlier figure was inflated by a small number of seeds.
2. **The Full hybrid is not better than a trained-nothing quantum layer.** Against the frozen random circuit the difference is +0.0035 (CI includes 0) at 8 epochs and +0.0013 (CI includes 0) at 20. Training the circuit parameters adds nothing measurable.
3. **It is not better than a stronger classical layer either.** Against an MLP head with about the same parameter count the difference is +0.0022 and +0.0004, both with CIs spanning zero.
4. **So the 'gap' is a weak control, not a quantum effect.** The 12-parameter matched classical layer is the worst arm. Frozen and MLP also beat it by 0.005–0.008, so any non-linear mixing layer lifts it, quantum or not.
5. **Longer training helps every arm** (about +0.014 AUC from 8 to 20 epochs) and compresses the differences further. All hybrids remain below XGBoost, which reached 0.977 at 50+50 shots in the earlier run.

## Caveats

- 16 pairs that share four sources, so they are not independent. The CIs are over pairs, not over independent datasets.
- Samples, noiseless exact simulation, one 4-qubit RealAmplitudes design, no hyper-parameter tuning, 20,000-flow-class training sets.
- A real quantum effect at a different qubit count, circuit or noise level is not ruled out, only this one.
