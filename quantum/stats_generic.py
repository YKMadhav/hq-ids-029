"""Paired stats between two models over seeds. Usage: python3 -I stats_generic.py CSV_A[,CSV_B..] OUT_CSV KEY_COLS(comma) METRIC PAIRS(a:b,...) [FILTER col=val]"""
import sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
R = pd.concat([pd.read_csv(f) for f in sys.argv[1].split(',')], ignore_index=True); keys = sys.argv[3].split(','); metric = sys.argv[4]; pairs = [p.split(':') for p in sys.argv[5].split(',')]
if len(sys.argv) > 6: c, v = sys.argv[6].split('='); R = R[R[c] == v]
rng = np.random.RandomState(0); out = []
for key, g in R.groupby(keys):
    P = g.pivot_table(index='seed', columns='model', values=metric)
    for a, b in pairs:
        if a not in P or b not in P: continue
        d = (P[a] - P[b]).dropna().values
        if len(d) < 5: continue
        p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0; bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
        out.append(dict(zip(keys, key if isinstance(key, tuple) else (key,)), a=a, b=b, n=len(d), mean_diff=d.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), dz=d.mean() / (d.std(ddof=1) + 1e-12), p=p, wins_a=int((d > 0).sum())))
S = pd.DataFrame(out); S['p_holm'] = np.nan
for (a, b), idx in S.groupby(['a', 'b']).groups.items():
    p = S.loc[idx, 'p'].values; o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    S.loc[idx, 'p_holm'] = adj
S.to_csv(sys.argv[2], index=False); pd.set_option('display.width', 220); print(S.round(4).to_string(index=False))
