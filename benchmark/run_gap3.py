"""Direction 2: is the Full-hybrid > matched-classical-layer gap at 50+50 shots real? Same protocol as run_novelty3.py (novel arm, k=50),
but 10 seeds, two training lengths (8 and 20 epochs) and extra controls: frozen random circuit, MLP head. Usage: python3 -I run_gap3.py [pairs_limit] [seeds]"""
import os, sys, time, numpy as np, pandas as pd
_r = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f'{_r}/benchmark'); sys.path.insert(0, f'{_r}/quantum')
import bcommon3 as B, qcommon as Q
from sklearn.metrics import roc_auc_score
D = B.load(); COLS = B.feats(D['NF3_UNSW']); X = {s: B.X_of(D[s], COLS) for s in B.SRC}
auc = lambda y, p: float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float('nan')
limit = int(sys.argv[1]) if len(sys.argv) > 1 else 99; SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 10
NTR, SHOT_W, NCAL, K = 8000, 10.0, 300, 50; rows = []; pairs = []
for F in B.MULTI:
    have = [s for s in B.SRC if (D[s].fam == F).sum() >= 100]
    pairs += [(F, T) for T in have if len(have) >= 2]
t0 = time.time()
for F, T in pairs[:limit]:
    others = [s for s in B.SRC if s != T]; dT = D[T]; famT = dT.fam.values; iF = np.flatnonzero(famT == F); iB = np.flatnonzero(famT == 'Benign')
    for seed in range(SEEDS):
        rs = np.random.RandomState(seed); pF = rs.permutation(iF); pB = rs.permutation(iB); cal = pB[:NCAL]; pB = pB[NCAL:]
        pool = np.vstack([X[s][np.flatnonzero((D[s].pool == 'balanced').values & (D[s].fam != F).values)] for s in others]); ypool = np.concatenate([D[s].Label.values[np.flatnonzero((D[s].pool == 'balanced').values & (D[s].fam != F).values)] for s in others])
        ii = rs.choice(len(ypool), NTR, replace=False); Xb, yb = pool[ii], ypool[ii]
        shF, shB = pF[:K], pB[:K]; tF, tB = pF[K:], pB[K:]
        Xtr = np.vstack([Xb, X[T][shF], X[T][shB]]); ytr = np.r_[yb, np.ones(K, int), np.zeros(K, int)]; w = np.r_[np.ones(len(yb)), np.full(2 * K, SHOT_W)]
        Xte = np.vstack([X[T][tF], X[T][tB]]); yte = np.r_[np.ones(len(tF), int), np.zeros(len(tB), int)]; ev = {'te': (Xte, yte), 'cal': (X[T][cal], np.zeros(len(cal), int))}
        for ep in (8, 20):
            for model in ('full', 'classical', 'frozen', 'mlp'):
                o, npar = Q.train_eval(model, Xtr, ytr, seed, ev, w=w, epochs=ep); s_te, s_cal = o['te'][3], o['cal'][3]; thr = float(np.quantile(s_cal, .95)); pred = s_te > thr
                rows.append(dict(family=F, target=T, seed=seed, epochs=ep, model=model, n_params=int(npar), auc=auc(yte, s_te), tpr=float(pred[yte == 1].mean()), fpr=float(pred[yte == 0].mean())))
    print(F, T, 'done', round(time.time() - t0), 's', flush=True); pd.DataFrame(rows).to_csv('results/v3_gap.csv', index=False)
