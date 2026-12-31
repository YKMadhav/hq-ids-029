"""Different-source novelty test on 4 NetFlow-v3 sources. Usage: python3 -I run_novelty3.py e1|nov [pairs_limit]
Novel arm: train on the OTHER sources with every row of family F removed; test F-vs-benign in the held-out target source.
Seen arm (control): same, but F rows from the other sources stay in training. Shots: k target F flows + k target benign flows (weight 10);
300 target benign flows are held out for the threshold (95th pct) and never trained on."""
import os, sys, numpy as np, pandas as pd, xgboost as xgb
_r = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f'{_r}/benchmark'); sys.path.insert(0, f'{_r}/quantum')
import bcommon3 as B
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
stage = sys.argv[1]; D = B.load(); COLS = B.feats(D['NF3_UNSW']); X = {s: B.X_of(D[s], COLS) for s in B.SRC}
auc = lambda y, p: float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float('nan')
XG = lambda seed, n=150: xgb.XGBClassifier(n_estimators=n, max_depth=6, learning_rate=.1, subsample=.8, colsample_bytree=.8, tree_method='hist', n_jobs=1, random_state=seed, verbosity=0)
TEMPORAL = [i for i, c in enumerate(COLS) if 'IAT' in c]; print(len(COLS), 'features,', len(TEMPORAL), 'temporal', flush=True)
if stage == 'e1':
    rows = []
    ben = {s: np.flatnonzero((D[s].fam == 'Benign').values) for s in B.SRC}; n = min(len(v) for v in ben.values()); n = min(n, 12000); rs = np.random.RandomState(0)
    Xb = np.vstack([X[s][rs.choice(ben[s], n, replace=False)] for s in B.SRC]); yb = np.repeat(np.arange(4), n)
    nontemp = [i for i in range(len(COLS)) if i not in TEMPORAL]
    for name, ix in [('all47', list(range(len(COLS)))), ('without_temporal', nontemp), ('temporal_only', TEMPORAL)]:
        oof = np.zeros((len(yb), 4))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xb, yb):
            m = XG(0, 120); m.fit(Xb[tr][:, ix], yb[tr]); oof[te] = m.predict_proba(Xb[te][:, ix])
        rows.append(dict(features=name, n_per_source=n, acc=float((oof.argmax(1) == yb).mean()), macro_auc=float(roc_auc_score(yb, oof, multi_class='ovr')), **{f'recall_{B.SRC[i]}': float((oof.argmax(1)[yb == i] == i).mean()) for i in range(4)}))
        print(rows[-1], flush=True)
    # all-attack and DoS-only for comparison
    for lab, sel in [('attack_only', lambda s: np.flatnonzero((D[s].Label == 1).values)), ('DoS_only', lambda s: np.flatnonzero((D[s].fam == 'DoS').values))]:
        n2 = min(len(sel(s)) for s in B.SRC); n2 = min(n2, 6000); XA = np.vstack([X[s][rs.choice(sel(s), n2, replace=False)] for s in B.SRC]); yA = np.repeat(np.arange(4), n2); oof = np.zeros((len(yA), 4))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(XA, yA):
            m = XG(0, 120); m.fit(XA[tr], yA[tr]); oof[te] = m.predict_proba(XA[te])
        rows.append(dict(features=lab, n_per_source=n2, acc=float((oof.argmax(1) == yA).mean()), macro_auc=float(roc_auc_score(yA, oof, multi_class='ovr')))); print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv('results/v3_e1_source_id.csv', index=False)
if stage == 'nov':
    import qcommon as Q
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 99; NTR, SHOT_W, NCAL = 8000, 10.0, 300; rows = []
    pairs = []
    for F in B.MULTI:
        have = [s for s in B.SRC if (D[s].fam == F).sum() >= 100]
        for T in have:
            if len(have) >= 2: pairs.append((F, T))
    print(len(pairs), 'pairs:', pairs[:limit], flush=True)
    for F, T in pairs[:limit]:
        others = [s for s in B.SRC if s != T]; dT = D[T]; yT = dT.Label.values; famT = dT.fam.values
        iF = np.flatnonzero(famT == F); iB = np.flatnonzero(famT == 'Benign')
        for seed in range(3):
            rs = np.random.RandomState(seed); pF = rs.permutation(iF); pB = rs.permutation(iB); cal = pB[:NCAL]; pB = pB[NCAL:]
            for arm in ['novel', 'seen']:
                pool, ypool = [], []
                for s in others:
                    ix = np.flatnonzero((D[s].pool == 'balanced').values & ((D[s].fam != F).values if arm == 'novel' else True)); pool.append(X[s][ix]); ypool.append(D[s].Label.values[ix])
                pool, ypool = np.vstack(pool), np.concatenate(ypool); ii = rs.choice(len(ypool), min(NTR, len(ypool)), replace=False); Xb, yb = pool[ii], ypool[ii]
                for k in ([0, 5, 20, 50] if arm == 'novel' else [0]):
                    shF, shB = pF[:k], pB[:k]; tF = pF[k:]; tB = pB[k:]
                    Xtr = np.vstack([Xb, X[T][shF], X[T][shB]]) if k else Xb; ytr = np.r_[yb, np.ones(k, int), np.zeros(k, int)] if k else yb; w = np.r_[np.ones(len(yb)), np.full(2 * k, SHOT_W)] if k else np.ones(len(yb))
                    Xte = np.vstack([X[T][tF], X[T][tB]]); yte = np.r_[np.ones(len(tF), int), np.zeros(len(tB), int)]
                    models = ['xgb'] + (['full', 'classical'] if (arm == 'novel' and k in (0, 50)) else [])
                    for model in models:
                        if model == 'xgb':
                            m = XG(seed); m.fit(Xtr, ytr, sample_weight=w); s_te, s_cal = m.predict_proba(Xte)[:, 1], m.predict_proba(X[T][cal])[:, 1]
                        else:
                            o, npar = Q.train_eval(model, Xtr, ytr, seed, {'te': (Xte, yte), 'cal': (X[T][cal], np.zeros(len(cal), int))}, w=w, epochs=8); s_te, s_cal = o['te'][3], o['cal'][3]
                        thr = float(np.quantile(s_cal, .95)); pred = s_te > thr
                        rows.append(dict(family=F, target=T, seed=seed, arm=arm, k=k, model=model, auc=auc(yte, s_te), tpr=float(pred[yte == 1].mean()), fpr=float(pred[yte == 0].mean()), n_F_test=int(len(tF)), n_B_test=int(len(tB))))
        # within-source reference: train on the target's own other families (balanced pool), test the same F-vs-benign
        iT = np.flatnonzero((dT.pool == 'balanced').values & (famT != F)); rs = np.random.RandomState(0); sel = rs.choice(iT, min(NTR, len(iT)), replace=False)
        m = XG(0); m.fit(X[T][sel], yT[sel]); bT = pB[~np.isin(pB, sel)][:20000]; Xte = np.vstack([X[T][pF], X[T][bT]]); yte = np.r_[np.ones(len(pF), int), np.zeros(len(bT), int)]   # never test on a training row
        rows.append(dict(family=F, target=T, seed=0, arm='within_source_family_unseen', k=0, model='xgb', auc=auc(yte, m.predict_proba(Xte)[:, 1]), tpr=float('nan'), fpr=float('nan'), n_F_test=int(len(pF)), n_B_test=int(len(bT))))
        print(F, T, 'done', flush=True); pd.DataFrame(rows).to_csv('results/v3_novelty.csv', index=False)
