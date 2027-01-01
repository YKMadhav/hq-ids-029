"""Harder novelty test: leave-one-family-out WITH shortcut screening. Features whose single-feature AUC (benign vs the OTHER attack families, training data only) is >= SCREEN are dropped for every model before training; the held-out family is never used to choose features.
For each dataset and each attack family F (>=250 flows after dedup): F is removed from training entirely.
k labelled flows of F (k in 0,5,20,50; weight SHOT_W each) are then added. Test = held-out half of F + held-out benign.
Models: xgb, full (4q hybrid), classical (param-matched). Metrics: AUC(F vs benign), TPR at 5% FPR (threshold from benign validation).
Usage: python3 -I run_novel.py OUT_CSV [seeds] [max_pairs]"""
import sys, glob, os, numpy as np, pandas as pd, xgboost as xgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qcommon as Q
from sklearn.metrics import roc_auc_score
ND = Q.ND; OUT = sys.argv[1]; SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 3; MAXP = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
SHOT_W, KS, NTRAIN, EPOCHS, SCREEN = 10.0, [0, 5, 20, 50], 8000, 8, 0.95
def load_nf():
    out = {}
    for k, key in {'NF_UNSW': 'UNSW-NB15', 'NF_TON': 'ToN-IoT', 'NF_CIC18': 'CSE-CIC-IDS2018'}.items():
        f = sorted(p for p in glob.glob(f'{ND}/*') if key in os.path.basename(p) and p.endswith('-v2_sample.csv'))[0]; d = pd.read_csv(f).drop(columns='sample_weight')
        F = [c for c in d.columns if c not in ('Label', 'Attack')]; d = d[~(d.groupby(F)['Label'].transform('nunique') > 1)].drop_duplicates(F).reset_index(drop=True)
        out[k] = (np.log1p(np.abs(d[F].values.astype(float))), d.Attack.values.astype(str))
    return out
def tpr_at_fpr(sb, sa, fpr=.05):
    thr = np.quantile(sb, 1 - fpr); return float((sa > thr).mean())
def fit_score(model, Xtr, ytr, w, seed, Xs):
    if model == 'xgb':
        m = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=.1, subsample=.8, colsample_bytree=.8, n_jobs=1, random_state=seed, verbosity=0)
        m.fit(Xtr, ytr, sample_weight=w); return {k: m.predict_proba(v)[:, 1] for k, v in Xs.items()}, None
    ev = {k: (v, np.zeros(len(v), dtype=int)) for k, v in Xs.items()}
    o, npar = Q.train_eval(model, Xtr, ytr, seed, ev, w=w, epochs=EPOCHS); return {k: o[k][3] for k in Xs}, npar
data = load_nf(); rows = []; done = 0
for ds, (X, att) in data.items():
    vc = pd.Series(att).value_counts(); fams = [f for f in vc.index if f != 'Benign' and vc[f] >= 250]
    for fam in fams:
        done += 1
        if done > MAXP: break
        for seed in range(SEEDS):
            rs = np.random.RandomState(seed * 1000 + 7); ib = rs.permutation(np.where(att == 'Benign')[0]); iF = rs.permutation(np.where(att == fam)[0]); io = rs.permutation(np.where((att != 'Benign') & (att != fam))[0])
            nb = len(ib); b_tr, b_va, b_te = ib[:int(.6 * nb)], ib[int(.6 * nb):int(.8 * nb)], ib[int(.8 * nb):]
            nf = len(iF); f_pool, f_te = iF[:nf // 2], iF[nf // 2:]
            o_tr = io[:int(.7 * len(io))]
            base = np.concatenate([b_tr, o_tr]); base = rs.choice(base, min(NTRAIN, len(base)), replace=False)
            yb = (att[base] != 'Benign').astype(int); keep = []
            for j in range(X.shape[1]):
                xj = X[base, j]
                if np.ptp(xj) == 0: continue
                u = roc_auc_score(yb, xj); u = max(u, 1 - u)
                if u < SCREEN: keep.append(j)
            if len(keep) < 4: keep = list(np.argsort([-np.ptp(X[base, j]) for j in range(X.shape[1])])[:4])
            X_full = X; X = X_full[:, keep]
            Xs = {'te': np.concatenate([X[b_te], X[f_te]]), 'va_b': X[b_va]}; yte = np.r_[np.zeros(len(b_te)), np.ones(len(f_te))].astype(int)
            mu, sd = X[base].mean(0), X[base].std(0) + 1e-9   # scale from the base training rows, as in the other experiments
            X_in = (X - mu) / sd
            Xs = {n: (v - mu) / sd for n, v in Xs.items()}
            for k in KS:
                shots = f_pool[:k]; idx = np.concatenate([base, shots]); ytr = np.r_[(att[base] != 'Benign').astype(int), np.ones(k, dtype=int)]; w = np.r_[np.ones(len(base)), np.full(k, SHOT_W)]
                if k == 0:
                    pass
                for model in ['xgb', 'full', 'classical']:
                    sc, npar = fit_score(model, X_in[idx], ytr, w, seed, Xs); st = sc['te']
                    rows.append(dict(n_kept=len(keep), dataset=ds, family=fam, n_family=int(vc[fam]), seed=seed, k=k, model=model, n_params=npar, auc=roc_auc_score(yte, st), tpr5=tpr_at_fpr(sc['va_b'], st[yte == 1])))
            X = X_full
        pd.DataFrame(rows).to_csv(OUT, index=False); print(ds, fam, 'done', len(rows), flush=True)
    if done > MAXP: break
pd.DataFrame(rows).to_csv(OUT, index=False); print('finished', len(rows))
