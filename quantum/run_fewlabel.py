"""Few-label cross-dataset transfer: full hybrid vs param-matched classical hybrid vs XGB. Source cap 20k + k labelled target flows (weighted), threshold calibrated on held-out benign target flows.
6 NetFlow pairs x 5 seeds x k in {100,1000}."""
import sys, os, time, numpy as np, pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import qcommon as Q
OUT = 'results/fewlabel.csv'; D, LOG = Q.load(); done = set()
if os.path.exists(OUT): d0 = pd.read_csv(OUT); done = set(zip(d0.pair, d0.seed, d0.k))
NF = ['NF_UNSW', 'NF_TON', 'NF_CIC18']
def thr(sb, a): n = len(sb); k = int(np.ceil((n + 1) * (1 - a))); return np.sort(sb)[min(k, n) - 1] if n else 1.0
for seed in range(5):
    for a in NF:
        for b in NF:
            if a == b: continue
            for k in (100, 1000):
                if (f'{a}->{b}', seed, k) in done: continue
                Xa, ya, Xb, yb = LOG[a], D[a][1], LOG[b], D[b][1]; mu, sd = Xa.mean(0), Xa.std(0) + 1e-9; za, zb = (Xa - mu) / sd, (Xb - Xb.mean(0)) / (Xb.std(0) + 1e-9)   # target normalised with its own unlabeled stats
                i = np.random.RandomState(seed).choice(len(ya), min(20000, len(ya)), replace=False); ti, rest = train_test_split(np.arange(len(yb)), train_size=k, stratify=yb, random_state=seed); tf, tc = train_test_split(ti, test_size=.5, stratify=yb[ti], random_state=seed)
                Xt = np.vstack([za[i], zb[tf]]); yt = np.r_[ya[i], yb[tf]]; w = np.r_[np.ones(len(i)), np.full(len(tf), len(i) / len(tf) * .5)]; rows = []
                for mode in ('full', 'classical'):
                    res, npar = Q.train_eval(mode, Xt, yt, seed, {'cal': (zb[tc], yb[tc]), 'rest': (zb[rest], yb[rest])}, w=w); pc, pr = res['cal'][3], res['rest'][3]
                    r = dict(pair=f'{a}->{b}', seed=seed, k=k, model=mode, auc=roc_auc_score(yb[rest], pr))
                    for al in (.01, .05): t = thr(pc[yb[tc] == 0], al); r[f'fpr@{int(al*100)}'] = float((pr[yb[rest] == 0] > t).mean()); r[f'recall@{int(al*100)}'] = float((pr[yb[rest] == 1] > t).mean())
                    rows.append(r)
                xg = XGBClassifier(n_estimators=150, max_depth=6, n_jobs=2, random_state=seed, eval_metric='logloss').fit(Xt, yt, sample_weight=w); pc, pr = xg.predict_proba(zb[tc])[:, 1], xg.predict_proba(zb[rest])[:, 1]
                r = dict(pair=f'{a}->{b}', seed=seed, k=k, model='xgb', auc=roc_auc_score(yb[rest], pr))
                for al in (.01, .05): t = thr(pc[yb[tc] == 0], al); r[f'fpr@{int(al*100)}'] = float((pr[yb[rest] == 0] > t).mean()); r[f'recall@{int(al*100)}'] = float((pr[yb[rest] == 1] > t).mean())
                rows.append(r); pd.DataFrame(rows).to_csv(OUT, mode='a', header=not os.path.exists(OUT), index=False); print(a, b, seed, k, flush=True)
