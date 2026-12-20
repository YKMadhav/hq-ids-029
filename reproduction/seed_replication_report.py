#!/usr/bin/env python3
"""Seed replication of the ablation and control comparisons.

Question: when the same comparison is run on two disjoint sets of seeds (0..H-1 and H..2H-1), how often do its direction and its significance agree?
Input : DIR/results/ablation_30seeds.csv and DIR/results/control_30seeds.csv holding 2*H seeds (produced by run_ablation.py with n_seeds=2H and run_control.py with HQIDS_N_SEEDS=2H).
Method: split by seed, run the repository's own statistics scripts (stats_ablation.py, stats_generic.py) unchanged on each half, and compare the two result tables row by row.
Usage : python3 reproduction/seed_replication_report.py DIR [H=30]
Output: DIR/replication/summary.json and DIR/replication/comparison_ablation.csv, comparison_control.csv
"""
import os, sys, json, subprocess
import numpy as np, pandas as pd

D = os.path.abspath(sys.argv[1]); H = int(sys.argv[2]) if len(sys.argv) > 2 else 30
Q = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'quantum')
OUT = os.path.join(D, 'replication'); os.makedirs(OUT, exist_ok=True)
ab = pd.read_csv(f'{D}/results/ablation_30seeds.csv'); ct = pd.read_csv(f'{D}/results/control_30seeds.csv')
assert ab.seed.nunique() >= 2 * H and ct.seed.nunique() >= 2 * H, f'need {2*H} seeds in both files (found {ab.seed.nunique()} and {ct.seed.nunique()})'
py = sys.executable


def run(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode: raise SystemExit(f'failed: {cmd}\n{r.stderr[-1500:]}')


halves = {'A': (0, H), 'B': (H, 2 * H)}
for name, (lo, hi) in halves.items():
    w = f'{OUT}/half_{name}'; os.makedirs(f'{w}/results', exist_ok=True)
    a = ab[(ab.seed >= lo) & (ab.seed < hi)]; c = ct[(ct.seed >= lo) & (ct.seed < hi)]
    a.to_csv(f'{w}/results/ablation.csv', index=False); c.to_csv(f'{w}/results/control.csv', index=False)
    run([py, '-I', f'{Q}/stats_ablation.py', 'results/ablation.csv', 'results/ablation_stats.json'], w)
    run([py, '-I', f'{Q}/stats_generic.py', 'results/ablation.csv,results/control.csv', 'results/control_stats.csv', 'dataset', 'auc',
         'full:classical,full:mlp,classical:bypass,mlp:bypass,xgb:mlp', 'eval=in_domain'], w)


def compare(fa, fb, keys, label):
    A = pd.read_csv(fa); B = pd.read_csv(fb)
    M = A.merge(B, on=keys, suffixes=('_A', '_B'))
    M['same_sign'] = np.sign(M.mean_diff_A) == np.sign(M.mean_diff_B)
    out = {'family': label, 'comparisons': int(len(M)), 'same_direction': float(M.same_sign.mean())}
    for pc in ('p', 'p_holm'):
        sa, sb = M[pc + '_A'] < 0.05, M[pc + '_B'] < 0.05
        out[f'{pc}_sig_A'] = int(sa.sum()); out[f'{pc}_sig_B'] = int(sb.sum())
        out[f'{pc}_both_sig'] = int((sa & sb).sum()); out[f'{pc}_significance_disagrees'] = int((sa != sb).sum())
        out[f'{pc}_significant_in_one_half_only_share'] = float(((sa != sb).sum()) / max(1, (sa | sb).sum()))
    out['median_abs_mean_diff_A'] = float(M.mean_diff_A.abs().median()); out['max_abs_mean_diff'] = float(max(M.mean_diff_A.abs().max(), M.mean_diff_B.abs().max()))
    out['median_abs_change_in_mean_diff'] = float((M.mean_diff_A - M.mean_diff_B).abs().median())
    M.to_csv(f'{OUT}/comparison_{label}.csv', index=False)
    return out


res = [compare(f'{OUT}/half_A/results/ablation_stats.csv', f'{OUT}/half_B/results/ablation_stats.csv', ['dataset', 'eval', 'metric', 'a', 'b'], 'ablation'),
       compare(f'{OUT}/half_A/results/control_stats.csv', f'{OUT}/half_B/results/control_stats.csv', ['dataset', 'a', 'b'], 'control')]
json.dump({'seeds_per_half': H, 'families': res}, open(f'{OUT}/summary.json', 'w'), indent=1)
for r in res:
    print(f"\n[{r['family']}] {r['comparisons']} comparisons, same direction in both halves: {100*r['same_direction']:.0f}%")
    for pc in ('p', 'p_holm'):
        print(f"  {pc:7s} significant (<0.05): half A {r[pc+'_sig_A']:3d}, half B {r[pc+'_sig_B']:3d}, both {r[pc+'_both_sig']:3d}, disagree {r[pc+'_significance_disagrees']:3d}")
    print(f"  typical |mean difference| {r['median_abs_mean_diff_A']:.4f}; typical change between halves {r['median_abs_change_in_mean_diff']:.4f}")
