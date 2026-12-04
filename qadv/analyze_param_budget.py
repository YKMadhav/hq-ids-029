"""Apply the pre-registered criterion (PARAM_BUDGET_PREREGISTRATION.md; run as pre-registered: 10 seeds, 6 budgets)."""
import glob, numpy as np, pandas as pd
from scipy import stats
d = pd.concat([pd.read_csv(f) for f in glob.glob('results/qadv/param_budget_[0-9].csv')])
n_seed = d.groupby('budget').seed.nunique().min(); full = d.groupby('seed').size(); d = d[d.seed.isin(full[full == full.max()].index)]
print('seeds used:', sorted(d.seed.unique()))
tab = d.pivot_table(index='budget', columns='model', values='test_auc').round(4); print(tab)
lat = d.pivot_table(index='budget', columns='model', values='latency_us').round(2); print(lat)
rows = []
for b, g in d.groupby('budget'):
    p = g.pivot(index='seed', columns='model', values='test_auc')
    cls = [c for c in p.columns if c != 'VQC']; best = p[cls].mean().idxmax(); diff = (p['VQC'] - p[best]).to_numpy()
    se = diff.std(ddof=1) / np.sqrt(len(diff)); t = stats.t.ppf(0.975, len(diff) - 1)
    rows.append(dict(budget=b, best_classical=best, vqc=p['VQC'].mean(), best=p[best].mean(), diff=diff.mean(), lo=diff.mean() - t * se, hi=diff.mean() + t * se, n=len(diff)))
r = pd.DataFrame(rows); print(r.round(4)); wins = int(((r.lo > 0)).sum()); print('budgets where VQC beats best classical with CI>0:', wins, 'of', len(r))
r.to_csv('results/qadv/param_budget_summary.csv', index=False); tab.to_csv('results/qadv/param_budget_auc_table.csv'); lat.to_csv('results/qadv/param_budget_latency_table.csv')

# ---- POST HOC: add the widened-grid classical models and re-compare ----
import os
if os.path.exists('results/qadv/param_budget_tuned.csv'):
    t_ = pd.read_csv('results/qadv/param_budget_tuned.csv'); a = pd.concat([d[['seed', 'budget', 'model', 'test_auc']], t_[['seed', 'budget', 'model', 'test_auc']]])
    print('\nPOST HOC (widened classical grid):'); print(a.pivot_table(index='budget', columns='model', values='test_auc').round(4))
    rows = []
    for b, g in a.groupby('budget'):
        p = g.pivot(index='seed', columns='model', values='test_auc'); cls = [c for c in p.columns if c != 'VQC']; best = p[cls].mean().idxmax()
        diff = (p['VQC'] - p[best]).to_numpy(); se = diff.std(ddof=1) / np.sqrt(len(diff)); tt = stats.t.ppf(0.975, len(diff) - 1)
        rows.append(dict(budget=b, best_classical=best, vqc=p['VQC'].mean(), best=p[best].mean(), diff=diff.mean(), lo=diff.mean() - tt * se, hi=diff.mean() + tt * se))
    rp = pd.DataFrame(rows); print(rp.round(4).to_string()); print('post hoc budgets with CI>0:', int((rp.lo > 0).sum()), 'of', len(rp))
    rp.to_csv('results/qadv/param_budget_posthoc_summary.csv', index=False)
