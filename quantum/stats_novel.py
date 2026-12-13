import sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
d = pd.read_csv(sys.argv[1]); pd.set_option('display.width', 200)
m = d.groupby(['dataset', 'family', 'k', 'model'])[['auc', 'tpr5']].mean().reset_index()   # mean over seeds -> one value per family
print('families:', m[['dataset', 'family']].drop_duplicates().shape[0], 'seeds:', d.seed.nunique())
print('\nMean AUC over families by k and model'); print(m.pivot_table(index='k', columns='model', values='auc').round(4))
print('\nMean TPR@5%FPR over families by k and model'); print(m.pivot_table(index='k', columns='model', values='tpr5').round(4))
print('\nZero-shot AUC by family (xgb / full / classical)'); z = m[m.k == 0].pivot_table(index=['dataset', 'family'], columns='model', values='auc').round(3); print(z.sort_values('xgb'))
rows = []; rng = np.random.RandomState(0)
for metric in ['auc', 'tpr5']:
    for k in sorted(m.k.unique()):
        P = m[m.k == k].pivot_table(index=['dataset', 'family'], columns='model', values=metric)
        for a, b in [('full', 'classical'), ('xgb', 'full'), ('xgb', 'classical')]:
            df = (P[a] - P[b]).values; p = wilcoxon(df).pvalue if np.any(df != 0) else 1.0
            bs = [rng.choice(df, len(df)).mean() for _ in range(2000)]
            rows.append(dict(metric=metric, k=k, a=a, b=b, mean_diff=df.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), a_wins=int((df > 0).sum()), n=len(df), p=p))
S = pd.DataFrame(rows); S['p_holm'] = np.nan
for metric in S.metric.unique():
    ix = S[S.metric == metric].sort_values('p').index; n = len(ix); run = 0
    for r, i in enumerate(ix):
        run = max(run, min(1, (n - r) * S.loc[i, 'p'])); S.loc[i, 'p_holm'] = run
print('\nPaired differences over families (Wilcoxon, bootstrap CI, Holm within metric)'); print(S.round(4).to_string(index=False))
print('\nGain from 0 -> 50 shots (AUC), per model'); G = m[m.metric if False else m.k.isin([0, 50])].pivot_table(index=['dataset', 'family', 'model'], columns='k', values='auc'); G['gain'] = G[50] - G[0]; print(G.groupby('model').gain.agg(['mean', 'median']).round(4))
S.to_csv(sys.argv[2], index=False)
