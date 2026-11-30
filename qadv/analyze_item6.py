import glob, numpy as np, pandas as pd
from scipy import stats
d = pd.concat([pd.read_csv(f) for f in glob.glob('results/qadv/item6_supervised_temporal*.csv')]).drop_duplicates(['seed', 'test_day', 'model'])
full = d.groupby('seed').size(); d = d[d.seed.isin(full[full == full.max()].index)]
print('seeds:', sorted(d.seed.unique()))
print(d.pivot_table(index='test_day', columns='model', values='auc').round(3).to_string())
print(d.pivot_table(index='test_day', columns='model', values='fpr95').round(3).to_string())
rows = []
for day, g in d.groupby('test_day'):
    p = g.pivot(index='seed', columns='model', values='auc')
    for ref in ('RBF-SVM(CV)', 'RandomForest'):
        diff = (p['QKernel-SVM(CV)'] - p[ref]).to_numpy(); se = diff.std(ddof=1) / np.sqrt(len(diff)); t = stats.t.ppf(.975, len(diff) - 1)
        rows.append(dict(test_day=day, vs=ref, diff=diff.mean(), lo=diff.mean() - t * se, hi=diff.mean() + t * se, n=len(diff)))
r = pd.DataFrame(rows); print(r.round(4).to_string()); r.to_csv('results/qadv/item6_summary.csv', index=False)
