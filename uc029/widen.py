#!/usr/bin/env python3
"""Sensitivity run, added AFTER the first results: wider grids for kernel and neighbour detectors, with and without TTL fields.
python3 -m uc029.widen SEED ...   |   python3 -m uc029.widen report"""
import sys, glob, numpy as np, pandas as pd
from uc029 import run as R

def detectors(Xfit, Xfit8, seed):
    for nu in (.001, .01):
        for bw in (.1, .25, .5, 1.0):
            def q(bw=bw, nu=nu):
                g = R.kernel_ocsvm(R.fidelity_kernel, R.zz_states(Xfit8, 2, bw), nu)
                return lambda Z: np.concatenate([g(R.zz_states(Z[i:i + 4000], 2, bw)) for i in range(0, len(Z), 4000)])
            yield 'Quantum kernel', '8', f'bw={bw},nu={nu}', q
        for bw in (1.0, 2.0, 4.0, 8.0):
            yield 'No-entanglement kernel', '8', f'bw={bw},nu={nu}', lambda bw=bw, nu=nu: R.kernel_ocsvm(lambda A, B: R._pk(A, B, bw), Xfit8, nu)
        for g in (1.0, 3.0, 10.0, 30.0):
            yield 'OCSVM RBF', '8', f'g={g},nu={nu}', lambda g=g, nu=nu: R.kernel_ocsvm(lambda A, B: R.rbf_kernel(A, B, gamma=g), Xfit8, nu)
            yield 'OCSVM Laplacian', '8', f'g={g},nu={nu}', lambda g=g, nu=nu: R.kernel_ocsvm(lambda A, B: R.laplacian_kernel(A, B, gamma=g), Xfit8, nu)
    for k in (1, 2, 3, 5, 10):
        for space, X, name in (('8', Xfit8, 'kNN (8 inputs)'), ('all', Xfit, 'kNN (all inputs)')):
            def knn(k=k, X=X):
                m = R.NearestNeighbors(n_neighbors=k).fit(X)
                return lambda Z: m.kneighbors(Z)[0].mean(1)
            yield name, space, f'k={k}', knn

def drop_ttl(data):
    cols = pd.read_csv(f'{R.REPO}/data_external/classical_raw/UNSW_NB15_testing-set.csv', nrows=0, encoding='utf-8-sig').columns
    num = [c for c in cols if c not in ('id', 'attack_cat', 'label', 'proto', 'service', 'state')]
    nf = R.bcommon3.feats(R.bcommon3.load()['NF3_UNSW'])
    keep = lambda names: [i for i, c in enumerate(names) if 'ttl' not in c.lower()]
    out = {}
    for n, d in data.items():
        if n == 'UNSW_official':
            out[n] = tuple((X[:, keep(num)], f) for X, f in d)
        else:
            out[n] = (d[0][:, keep(nf)], d[1])
    return out

def report():
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{R.REPO}/uc029/results/wide_*.csv'))], ignore_index=True)
    rows = []
    for (v, ds, seed, alpha, det), g in d.groupby(['variant', 'dataset', 'seed', 'alpha', 'detector']):
        fams = sorted(g.family.unique())
        for i, f in enumerate(fams):
            dev = g[(g.kind == 'dev') & g.family.isin([x for j, x in enumerate(fams) if j % 3 != i % 3])]
            best = dev.groupby('setting')[['recall', 'auc']].mean().sort_values(['recall', 'auc'], ascending=False).index[0]
            r = g[(g.kind == 'tst') & (g.family == f) & (g.setting == best)].iloc[0]
            rows.append(dict(variant=v, dataset=ds, seed=seed, alpha=alpha, detector=det, setting=best, recall=r.recall, fpr=r.fpr, auc=r.auc))
    F = pd.DataFrame(rows)
    A = F.groupby(['variant', 'alpha', 'detector', 'dataset'])[['recall', 'fpr', 'auc']].mean().groupby(['variant', 'alpha', 'detector']).mean()
    A.to_csv(f'{R.REPO}/uc029/results/wide_summary.csv')
    T = (100 * A.recall).round(1).unstack([0, 1]); T.columns = [f'{"all fields" if v == "all" else "no TTL"}, FPR {100 * a:g}%' for v, a in T.columns]
    T = T.sort_values(T.columns[1], ascending=False)
    md = ['', '## Sensitivity: wider grids, and TTL fields removed (added after the first results; 3 seeds)', '',
          'Recall on unseen families %, mean over 5 datasets. 8 settings per kernel detector, 5 per neighbour detector.', '',
          '| detector | ' + ' | '.join(T.columns) + ' |', '|---' * (len(T.columns) + 1) + '|'] + [f'| {i} | ' + ' | '.join(f'{x:.1f}' for x in r) + ' |' for i, r in T.iterrows()]
    open(f'{R.REPO}/uc029/RESULTS.md', 'a').write('\n'.join(md) + '\n')
    print('\n'.join(md))
    print(F[F.detector == 'Quantum kernel'].setting.value_counts().to_dict())

if __name__ == '__main__':
    if sys.argv[1] == 'report':
        report()
    else:
        R.detectors = detectors
        data = {'UNSW_official': R.load_unsw(), **R.load_nf3()}
        variants = {'all': data, 'nottl': drop_ttl(data)}
        for seed in map(int, sys.argv[1:]):
            for v, dd in variants.items():
                rows = []
                for n, d in dd.items():
                    rows += [dict(x, variant=v) for x in R.run(n, d, seed)]; print(seed, v, n, flush=True)
                pd.DataFrame(rows).to_csv(f'{R.REPO}/uc029/results/wide_{v}_seed{seed}.csv', index=False)
