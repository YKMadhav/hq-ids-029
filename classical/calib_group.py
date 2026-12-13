"""Direction 1b/2: threshold calibration under shift + group splits.
Usage: python3 -I calib_group.py DATA_DIR TON_CSV OUT_DIR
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

def feats(df): return np.log1p(np.abs(df[AL].values.astype(float)))
def z(X): return (X - X.mean(0)) / (X.std(0) + 1e-9)
XGB = lambda s: XGBClassifier(n_estimators=150, max_depth=4, learning_rate=.1, subsample=.8, n_jobs=2, random_state=s, eval_metric='logloss')
def thr_conf(sb, alpha):  # finite-sample-corrected upper quantile of benign scores
    n = len(sb); k = int(np.ceil((n + 1) * (1 - alpha))); return np.sort(sb)[min(k, n) - 1] if n else 1.0
def ev(y, p, thr): yh = p > thr; return dict(recall=float(yh[y == 1].mean()), fpr=float(yh[y == 0].mean()))
rows = []
for src in DS:
    for dst in DS:
        if src == dst: continue
        A, B = DS[src], DS[dst]; Xa, Xb = z(feats(A)), z(feats(B)); yA, yB = A.y.values, B.y.values
        for s in range(5):
            ia, iv = train_test_split(np.arange(len(yA)), test_size=.2, stratify=yA, random_state=s); ia = ia[:60000]
            m = XGB(s).fit(Xa[ia], yA[ia]); pv = m.predict_proba(Xa[iv])[:, 1]; pb = m.predict_proba(Xb)[:, 1]
            for alpha in (.01, .05):
                rows.append(dict(src=src, dst=dst, seed=s, alpha=alpha, method='source_val_threshold', k=0, auc=roc_auc_score(yB, pb), **ev(yB, pb, thr_conf(pv[yA[iv] == 0], alpha))))
            rows.append(dict(src=src, dst=dst, seed=s, alpha=0, method='fixed_0.5', k=0, auc=roc_auc_score(yB, pb), **ev(yB, pb, .5)))
            for k in (100, 1000):  # labelled target sample: retrain with it AND calibrate threshold on held-out benign target flows
                ti, rest = train_test_split(np.arange(len(yB)), train_size=k, stratify=yB, random_state=s)
                tf, tc = train_test_split(ti, test_size=.5, stratify=yB[ti], random_state=s)   # half to fit, half to calibrate
                w = np.r_[np.ones(len(ia)), np.full(len(tf), len(ia) / len(tf) * .5)]
                m2 = XGB(s).fit(np.r_[Xa[ia], Xb[tf]], np.r_[yA[ia], yB[tf]], sample_weight=w); pc = m2.predict_proba(Xb[tc])[:, 1]; pt = m2.predict_proba(Xb[rest])[:, 1]
                for alpha in (.01, .05):
                    nb = int((yB[tc] == 0).sum()); rows.append(dict(src=src, dst=dst, seed=s, alpha=alpha, method='target_calibrated', k=k, n_benign_cal=nb, auc=roc_auc_score(yB[rest], pt), **ev(yB[rest], pt, thr_conf(pc[yB[tc] == 0], alpha))))
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/calibration_all.csv', index=False)
S = R.groupby(['method', 'k', 'alpha']).agg(auc=('auc', 'mean'), recall=('recall', 'mean'), fpr_mean=('fpr', 'mean'), fpr_median=('fpr', 'median'), fpr_p90=('fpr', lambda v: np.quantile(v, .9))).round(3)
S.to_csv(f'{OUT}/calibration_summary.csv'); pd.set_option('display.width', 200); print(S.to_string())
# ---- group splits (unseen hosts / protocols) ----
from sklearn.model_selection import GroupKFold
g = []
tt = t.copy(); tn = lambda c: pd.to_numeric(tt[c], errors='coerce').fillna(0)
NUMc = ['duration', 'src_bytes', 'dst_bytes', 'missed_bytes', 'src_pkts', 'src_ip_bytes', 'dst_pkts', 'dst_ip_bytes']
XT = tt[NUMc].apply(pd.to_numeric, errors='coerce').fillna(0)
for c in ['proto', 'service', 'conn_state']: XT = XT.join(pd.get_dummies(tt[c].astype(str), prefix=c).astype(float))
XT = np.log1p(np.abs(XT.values)); yT = tt.label.values
for name, groups in [('TON_by_dst_ip', tt.dst_ip.values), ('TON_by_src_ip', tt.src_ip.values)]:
    for f, (a, b) in enumerate(GroupKFold(5).split(XT, yT, groups)):
        if len(set(yT[b])) < 2 or len(set(yT[a])) < 2: continue
        p = XGBClassifier(n_estimators=200, max_depth=6, n_jobs=2, eval_metric='logloss').fit(XT[a], yT[a]).predict_proba(XT[b])[:, 1]; g.append(dict(split=name, fold=f, acc=float(((p > .5) == yT[b]).mean()), auc=roc_auc_score(yT[b], p)))
uu = u.copy(); XU = np.log1p(np.abs(uu[FE].values.astype(float))); yU = uu.label.values
for pr in ['tcp', 'udp']:   # leave one protocol out
    te_i = np.where(uu.proto.values == pr)[0]; tr_i = np.where(uu.proto.values != pr)[0]
    if len(set(yU[te_i])) < 2: continue
    p = XGBClassifier(n_estimators=200, max_depth=6, n_jobs=2, eval_metric='logloss').fit(XU[tr_i], yU[tr_i]).predict_proba(XU[te_i])[:, 1]; g.append(dict(split=f'UNSW_leave_out_proto_{pr}', fold=0, acc=float(((p > .5) == yU[te_i]).mean()), auc=roc_auc_score(yU[te_i], p)))
G = pd.DataFrame(g); G.to_csv(f'{OUT}/group_splits.csv', index=False); print(G.groupby('split')[['acc', 'auc']].agg(['mean', 'min']).round(3).to_string())
