import glob, sys, numpy as np, pandas as pd
from scipy import stats
PREFIX = sys.argv[1] if len(sys.argv) > 1 else 'qkd_eval'; SUMMARY = sys.argv[2] if len(sys.argv) > 2 else 'qkd_summary'
d = pd.concat([pd.read_csv(f) for f in glob.glob(f'results/qadv/{PREFIX}_[0-9].csv')])
Q = ['QKernel-SVM(CV)', 'VQC(69p)']; rows = []
for task in ('T1', 'T2'):
    g = d[d.task == task].groupby(['seed', 'model'])[['auc', 'fpr95']].mean().reset_index()
    p = g.pivot(index='seed', columns='model', values='auc'); f = g.pivot(index='seed', columns='model', values='fpr95')
    print(task, 'mean AUC'); print(p.mean().round(4).to_string()); print('mean FPR@95TPR'); print(f.mean().round(3).to_string())
    cls = [c for c in p.columns if c not in Q]; bc = p[cls].mean().idxmax(); bq = p[Q].mean().idxmax(); diff = (p[bq] - p[bc]).to_numpy()
    se = diff.std(ddof=1) / np.sqrt(len(diff)); t = stats.t.ppf(.975, len(diff) - 1)
    rows.append(dict(task=task, best_quantum=bq, best_classical=bc, q=p[bq].mean(), c=p[bc].mean(), diff=diff.mean(), lo=diff.mean() - t * se, hi=diff.mean() + t * se, n=len(diff)))
r = pd.DataFrame(rows); print(r.round(4).to_string()); r.to_csv(f'results/qadv/{SUMMARY}.csv', index=False)
h = d[d.task == 'T2'].pivot_table(index='held_out', columns='model', values='auc').round(3); print(h)
