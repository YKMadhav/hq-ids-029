"""Paired statistics for the ablation. Usage: python3 -I stats_ablation.py RESULTS_CSV OUT_JSON
Comparisons per (dataset, eval): full-bypass, full-frozen, frozen-bypass, xgb-full on AUC and balanced accuracy.
Wilcoxon signed-rank (exact when possible), mean paired difference with 95% bootstrap CI, Cohen's dz, Holm correction within each family."""
import sys, json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
R = pd.read_csv(sys.argv[1]); rng = np.random.RandomState(0); out = []
for (ds, ev), g in R.groupby(['dataset', 'eval']):
    for metric in ('auc', 'bal_acc'):
        P = g.pivot_table(index='seed', columns='model', values=metric)
        for a, b in [('full', 'bypass'), ('full', 'frozen'), ('frozen', 'bypass'), ('xgb', 'full')]:
            d = (P[a] - P[b]).dropna().values
            if len(d) < 5: continue
            try: p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            except ValueError: p = 1.0
            bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
            out.append(dict(dataset=ds, eval=ev, metric=metric, a=a, b=b, n=len(d), mean_diff=d.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), dz=d.mean() / (d.std(ddof=1) + 1e-12), p=p, wins_a=int((d > 0).sum())))
S = pd.DataFrame(out)
S['p_holm'] = np.nan
for (metric, a, b), idx in S.groupby(['metric', 'a', 'b']).groups.items():
    p = S.loc[idx, 'p'].values; order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(order): run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    S.loc[idx, 'p_holm'] = adj
S.to_csv(sys.argv[2].replace('.json', '.csv'), index=False); pd.set_option('display.width', 220); pd.set_option('display.max_rows', 200)
print(S[S.metric == 'auc'].round(4).to_string(index=False))
