#!/usr/bin/env python3
"""Choose each detector's setting on development families, score it on held-out families.  python3 uc029/analyse.py"""
import glob, os, numpy as np, pandas as pd
from scipy import stats
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{R}/raw_seed*.csv'))], ignore_index=True)
QUANTUM, INSPIRED = ['Quantum kernel'], ['No-entanglement kernel', 'MPS Born machine']
rows = []
for (ds, seed, alpha, det), g in d.groupby(['dataset', 'seed', 'alpha', 'detector']):
    fams = sorted(g.family.unique())
    for i, f in enumerate(fams):
        dev = g[(g.kind == 'dev') & g.family.isin([x for j, x in enumerate(fams) if j % 3 != i % 3])]
        best = dev.groupby('setting')[['recall', 'auc']].mean().sort_values(['recall', 'auc'], ascending=False).index[0]
        r = g[(g.kind == 'tst') & (g.family == f) & (g.setting == best)].iloc[0]
        rows.append(dict(dataset=ds, seed=seed, alpha=alpha, detector=det, family=f, setting=best, recall=r.recall, fpr=r.fpr, auc=r.auc,
                         fit_s=r.fit_s, flows_per_s=r.flows_per_s))
F = pd.DataFrame(rows); F.to_csv(f'{R}/per_family.csv', index=False)
S = F.groupby(['dataset', 'seed', 'alpha', 'detector'])[['recall', 'fpr', 'auc', 'fit_s', 'flows_per_s']].mean().reset_index()
for p, tag in ((.01, '1pct'), (.001, '0p1pct')):
    S[f'precision_{tag}'] = p * S.recall / (p * S.recall + (1 - p) * S.fpr).replace(0, np.nan)
    S[f'false_alarms_per_million_{tag}'] = S.fpr * (1 - p) * 1e6
S.to_csv(f'{R}/per_seed.csv', index=False)
M = S.drop(columns='seed').groupby(['dataset', 'alpha', 'detector']).mean().reset_index(); M.to_csv(f'{R}/summary_by_dataset.csv', index=False)
A = M.drop(columns='dataset').groupby(['alpha', 'detector']).mean(); A.to_csv(f'{R}/summary_overall.csv')
C = []
for alpha in (.01, .001):
    for m in ('recall', 'auc', 'fpr'):
        P = S[S.alpha == alpha].pivot_table(index=['seed', 'dataset'], columns='detector', values=m)
        classical = [c for c in P.columns if c not in QUANTUM + INSPIRED]
        for other in [c for c in P.columns if c != 'Quantum kernel']:
            diff = P['Quantum kernel'] - P[other]; s = diff.groupby('seed').mean(); h = stats.t.ppf(.975, len(s) - 1) * s.std(ddof=1) / np.sqrt(len(s)) if len(s) > 1 else np.nan
            C.append(dict(alpha=alpha, metric=m, versus=other, diff=s.mean(), lo=s.mean() - h, hi=s.mean() + h,
                          datasets_quantum_higher=int((diff.groupby('dataset').mean() > 0).sum()), datasets=diff.index.get_level_values(1).nunique()))
pd.DataFrame(C).to_csv(f'{R}/quantum_vs_others.csv', index=False)
pd.set_option('display.width', 200)
print('seeds', sorted(S.seed.unique()), 'datasets', sorted(S.dataset.unique()))
for alpha in (.01, .001):
    print(f'\n== target FPR {alpha}: mean over datasets and seeds')
    x = A.loc[alpha].sort_values('recall', ascending=False)
    print(x[['recall', 'fpr', 'auc', 'precision_1pct', 'precision_0p1pct', 'false_alarms_per_million_1pct', 'flows_per_s']].round(4).to_string())
    print(M[M.alpha == alpha].pivot(index='detector', columns='dataset', values='recall').round(3).to_string())
    print(M[M.alpha == alpha].pivot(index='detector', columns='dataset', values='fpr').round(4).to_string())
print(pd.DataFrame(C).query("metric != 'fpr'").round(4).to_string(index=False))
