"""Direction 1: can classical tricks make flow detectors transfer across UNSW / CIC / TON?
Usage: python3 -I transfer_fix.py DATA_DIR TON_CSV OUT_DIR
Variants (all use only 10 aligned features; target labels are NEVER used except in the few-label variant):
 raw        : log1p + scaler fit on source (baseline)
 zscore     : log1p, each dataset standardised with ITS OWN statistics (target unlabeled data used -> transductive)
 quantile   : each dataset rank-transformed to uniform with its own statistics
 coral      : zscore + source covariance re-coloured to target covariance
 shape      : only scale-free features (fwd packet/byte ratio, mean sizes) + zscore
 multisource: train on the two other datasets (each normalised on its own), test on the third
 fewlabel   : zscore + k labelled target flows added to training (k=100,1000)
"""
import sys, glob, json, os, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from xgboost import XGBClassifier
D, TON, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True)
rd = lambda p: pd.read_csv(p, encoding='utf-8-sig')
def derive(dur, sp, dp, sb, db):
    dur = np.maximum(np.asarray(dur, float), 1e-6); sp, dp, sb, db = [np.asarray(v, float) for v in (sp, dp, sb, db)]
    return pd.DataFrame(dict(dur=dur, spkts=sp, dpkts=dp, sbytes=sb, dbytes=db, rate=(sp + dp) / dur, sload=sb * 8 / dur, dload=db * 8 / dur, smean=sb / np.maximum(sp, 1), dmean=db / np.maximum(dp, 1)))
AL = ['dur', 'spkts', 'dpkts', 'sbytes', 'dbytes', 'rate', 'sload', 'dload', 'smean', 'dmean']
t = rd(TON); ID = ['src_ip', 'src_port', 'dst_ip', 'dst_port']; base = [c for c in t.columns if c not in ('label', 'type')]
t = t[~(t.groupby(base)['label'].transform('nunique') > 1)].drop_duplicates(base); t = t.drop_duplicates([c for c in base if c not in ID]).reset_index(drop=True)
nn = lambda c: pd.to_numeric(t[c], errors='coerce').fillna(0)
TONa = derive(nn('duration'), nn('src_pkts'), nn('dst_pkts'), nn('src_bytes'), nn('dst_bytes')); TONa['y'] = t.label.values
tr_ = pd.concat([rd(f) for f in sorted(glob.glob(f'{D}/*UNSW*part*'))], ignore_index=True); te_ = rd(glob.glob(f'{D}/*testing-set.csv')[0]); u = pd.concat([tr_, te_], ignore_index=True)
FE = [c for c in tr_.columns if c not in ['id', 'proto', 'service', 'state', 'attack_cat', 'label']]
u = u[~(u.groupby(FE)['label'].transform('nunique') > 1)].drop_duplicates(FE).reset_index(drop=True)
UNa = derive(u.dur, u.spkts, u.dpkts, u.sbytes, u.dbytes); UNa['y'] = u.label.values
c = rd(glob.glob(f'{D}/*cicids*')[0]); CIa = derive(c['Flow Duration'] / 1e6, c['Total Fwd Packets'], c['Total Backward Packets'], c['Total Length of Fwd Packets'], c['Total Length of Bwd Packets'])
CIa['y'] = (c.Label != 'BENIGN').astype(int).values; CIa = CIa.replace([np.inf, -np.inf], np.nan).dropna().drop_duplicates().reset_index(drop=True)
DS = {'UNSW': UNa, 'CIC': CIa, 'TON': TONa}
SHAPE = lambda df: pd.DataFrame(dict(fpr_=df.spkts / (df.spkts + df.dpkts).clip(lower=1), fbr=df.sbytes / (df.sbytes + df.dbytes).clip(lower=1), smean=df.smean, dmean=df.dmean))
def feats(df, cols=None): X = (SHAPE(df) if cols == 'shape' else df[AL]).values.astype(float); return np.log1p(np.abs(X))
def z(X): return (X - X.mean(0)) / (X.std(0) + 1e-9)
def q(X): return QuantileTransformer(n_quantiles=200, output_distribution='uniform', random_state=0).fit_transform(X)
def coral(Xs, Xt):
    Cs = np.cov(Xs, rowvar=False) + np.eye(Xs.shape[1]) * 1e-3; Ct = np.cov(Xt, rowvar=False) + np.eye(Xt.shape[1]) * 1e-3
    def mp(C, p): w, V = np.linalg.eigh(C); return (V * np.maximum(w, 1e-9) ** p) @ V.T
    return Xs @ mp(Cs, -.5) @ mp(Ct, .5)
MK = {'logreg': lambda s: LogisticRegression(max_iter=2000), 'xgb': lambda s: XGBClassifier(n_estimators=150, max_depth=4, learning_rate=.1, subsample=.8, n_jobs=2, random_state=s, eval_metric='logloss')}
def cap(X, y, n, s): i = np.random.RandomState(s).choice(len(y), min(n, len(y)), replace=False); return X[i], y[i]
rows = []
def rec(variant, src, dst, nm, s, y, p): rows.append(dict(variant=variant, src=src, dst=dst, model=nm, seed=s, auc=roc_auc_score(y, p), bal_acc=balanced_accuracy_score(y, p > .5)))
for s in range(2):
    for src in DS:
        for dst in DS:
            if src == dst: continue
            A, B = DS[src], DS[dst]; yA, yB = A.y.values, B.y.values
            for nm, mk in MK.items():
                for var in ['raw', 'zscore', 'quantile', 'coral', 'shape']:
                    cols = 'shape' if var == 'shape' else None; Xa, Xb = feats(A, cols), feats(B, cols)
                    if var == 'raw': mu, sd = Xa.mean(0), Xa.std(0) + 1e-9; Xa, Xb = (Xa - mu) / sd, (Xb - mu) / sd
                    elif var in ('zscore', 'shape'): Xa, Xb = z(Xa), z(Xb)
                    elif var == 'quantile': Xa, Xb = q(Xa), q(Xb)
                    elif var == 'coral': Xa, Xb = coral(z(Xa), z(Xb)), z(Xb)
                    Xa_, ya_ = cap(Xa, yA, 60000, s); m = mk(s).fit(Xa_, ya_); rec(var, src, dst, nm, s, yB, m.predict_proba(Xb)[:, 1])
                for k in (100, 1000):  # few labelled target flows
                    Xa, Xb = z(feats(A)), z(feats(B)); ti, te = train_test_split(np.arange(len(yB)), train_size=k, stratify=yB, random_state=s)
                    Xa_, ya_ = cap(Xa, yA, 60000, s); w = np.r_[np.ones(len(ya_)), np.full(k, len(ya_) / k * .5)]
                    m = mk(s).fit(np.r_[Xa_, Xb[ti]], np.r_[ya_, yB[ti]], sample_weight=w); rec(f'fewlabel_{k}', src, dst, nm, s, yB[te], m.predict_proba(Xb[te])[:, 1])
    for dst in DS:   # multi-source
        srcs = [k for k in DS if k != dst]; parts = [cap(z(feats(DS[k])), DS[k].y.values, 30000, s) for k in srcs]; Xa = np.vstack([p[0] for p in parts]); ya = np.concatenate([p[1] for p in parts]); Xb = z(feats(DS[dst]))
        for nm, mk in MK.items(): m = mk(s).fit(Xa, ya); rec('multisource_zscore', '+'.join(srcs), dst, nm, s, DS[dst].y.values, m.predict_proba(Xb)[:, 1])
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/transfer_fix_all.csv', index=False)
pd.set_option('display.width', 200)
print(R.groupby(['variant', 'model']).auc.mean().unstack().round(3).to_string())
print(R[R.model == 'xgb'].pivot_table(index=['variant'], columns=['src', 'dst'], values='auc').round(2).to_string())
