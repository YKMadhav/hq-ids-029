"""TON_IoT network + 3-way cross-dataset study. Usage: python3 -I ton_cross.py DATA_DIR TON_CSV OUT_DIR"""
import sys, glob, json, os, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score, recall_score, confusion_matrix
from xgboost import XGBClassifier
D, TON, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True)
rd = lambda p: pd.read_csv(p, encoding='utf-8-sig')
log = {}; rows = []
# ---------------- TON_IoT ----------------
t = rd(TON); log['ton_raw'] = len(t); log['ton_attack_rate_raw'] = float(t.label.mean())
CAT = ['proto', 'service', 'conn_state']; ID = ['src_ip', 'src_port', 'dst_ip', 'dst_port']
NUM = ['duration', 'src_bytes', 'dst_bytes', 'missed_bytes', 'src_pkts', 'src_ip_bytes', 'dst_pkts', 'dst_ip_bytes']
def tonX(df, ids):
    X = df[NUM].apply(pd.to_numeric, errors='coerce').fillna(0).copy()
    for c in CAT: X = X.join(pd.get_dummies(df[c].astype(str), prefix=c).astype(float))
    if ids:
        X['src_port'] = pd.to_numeric(df.src_port, errors='coerce').fillna(0); X['dst_port'] = pd.to_numeric(df.dst_port, errors='coerce').fillna(0)
        for c in ('src_ip', 'dst_ip'): X[c + '_code'] = df[c].astype('category').cat.codes   # categorical code of the address
    return X
base = [c for c in t.columns if c not in ('label', 'type')]
conf = t.groupby(base)['label'].transform('nunique') > 1; log['ton_conflicting'] = int(conf.sum())
t = t[~conf]; t = t.drop_duplicates(base).reset_index(drop=True); log['ton_clean'] = len(t); log['ton_attack_rate_clean'] = float(t.label.mean())
t2 = t.drop_duplicates([c for c in base if c not in ID]); log['ton_clean_ignoring_ip_port'] = len(t2)
t2 = t2.reset_index(drop=True)
def prep(Xtr):
    Xtr = np.asarray(Xtr, float); cols = (Xtr.min(0) >= 0) & (pd.DataFrame(Xtr).skew().values > 1); f = lambda A: np.where(cols, np.log1p(np.abs(A)), A)
    sc = StandardScaler().fit(f(Xtr)); return lambda A: sc.transform(f(np.asarray(A, float)))
MK = lambda s: {'logreg': LogisticRegression(max_iter=3000), 'rf': RandomForestClassifier(120, n_jobs=2, random_state=s, min_samples_leaf=2),
                'xgb': XGBClassifier(n_estimators=250, max_depth=6, learning_rate=.1, subsample=.8, n_jobs=2, random_state=s, eval_metric='logloss'),
                'mlp': MLPClassifier((64, 32), max_iter=200, early_stopping=True, random_state=s)}
def met(y, p): yh = p > .5; tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel(); return dict(acc=accuracy_score(y, yh), bal_acc=balanced_accuracy_score(y, yh), recall=tp / (tp + fn), fpr=fp / (fp + tn), auc=roc_auc_score(y, p))
y = t2.label.values
for setting, ids in [('TON_without_ip_port', False), ('TON_WITH_ip_port', True)]:
    X = tonX(t2, ids).values
    for s in range(3):
        a, ts = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=s); f = prep(X[a])
        for n, m in MK(s).items():
            if setting.endswith('port') and ids and n == 'mlp': continue
            p = m.fit(f(X[a]), y[a]).predict_proba(f(X[ts]))[:, 1]; rows.append(dict(exp=setting, model=n, seed=s, **met(y[ts], p)))
# IP/port-only model (pure shortcut test)
Xi = tonX(t2, True)[['src_port', 'dst_port', 'src_ip_code', 'dst_ip_code']].values; a, ts = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=0)
p = XGBClassifier(n_estimators=200, n_jobs=2, eval_metric='logloss').fit(Xi[a], y[a]).predict_proba(Xi[ts])[:, 1]; rows.append(dict(exp='TON_ONLY_ip_port_features', model='xgb', seed=0, **met(y[ts], p)))
# leave-one-attack-type-out on TON (no ip/port)
X = tonX(t2, False).values; ty = t2.type.values; ben = np.where(ty == 'normal')[0]
for fam in sorted(set(ty) - {'normal'}):
    ho = np.where(ty == fam)[0]; rng = np.random.RandomState(0); bh = rng.choice(ben, size=min(len(ben) // 5, max(len(ho), 50)), replace=False)
    test = np.concatenate([ho, bh]); trn = np.setdiff1d(np.arange(len(y)), test); trn = trn[ty[trn] != fam]; f = prep(X[trn])
    p = MK(0)['xgb'].fit(f(X[trn]), y[trn]).predict_proba(f(X[test]))[:, 1]; rows.append(dict(exp=f'TON_leave_out_{fam}', model='xgb', seed=0, recall_unseen=float(recall_score(y[test][y[test] == 1], p[y[test] == 1] > .5)), **met(y[test], p)))
# ---------------- 3-way aligned cross dataset ----------------
AL = ['dur', 'spkts', 'dpkts', 'sbytes', 'dbytes', 'rate', 'sload', 'dload', 'smean', 'dmean']
def derive(dur, sp, dp, sb, db):
    dur = np.maximum(np.asarray(dur, float), 1e-6); sp, dp, sb, db = [np.asarray(v, float) for v in (sp, dp, sb, db)]
    return pd.DataFrame(dict(dur=dur, spkts=sp, dpkts=dp, sbytes=sb, dbytes=db, rate=(sp + dp) / dur, sload=sb * 8 / dur, dload=db * 8 / dur, smean=sb / np.maximum(sp, 1), dmean=db / np.maximum(dp, 1)))
n = lambda c: pd.to_numeric(t2[c], errors='coerce').fillna(0)
TONa = derive(t2.duration.pipe(pd.to_numeric, errors='coerce').fillna(0), n('src_pkts'), n('dst_pkts'), n('src_bytes'), n('dst_bytes')); TONa['y'] = y
tr_ = pd.concat([rd(f) for f in sorted(glob.glob(f'{D}/*UNSW*part*'))], ignore_index=True); te_ = rd(glob.glob(f'{D}/*testing-set.csv')[0]); u = pd.concat([tr_, te_], ignore_index=True)
FE = [c for c in tr_.columns if c not in ['id', 'proto', 'service', 'state', 'attack_cat', 'label']]
u = u[~(u.groupby(FE)['label'].transform('nunique') > 1)].drop_duplicates(FE).reset_index(drop=True)
UNa = derive(u.dur, u.spkts, u.dpkts, u.sbytes, u.dbytes); UNa['y'] = u.label.values
c = rd(glob.glob(f'{D}/*cicids*')[0]); CIa = derive(c['Flow Duration'] / 1e6, c['Total Fwd Packets'], c['Total Backward Packets'], c['Total Length of Fwd Packets'], c['Total Length of Bwd Packets']); CIa['y'] = (c.Label != 'BENIGN').astype(int).values
CIa = CIa.replace([np.inf, -np.inf], np.nan).dropna().drop_duplicates().reset_index(drop=True)
DS = {'UNSW': UNa, 'CIC': CIa, 'TON': TONa}; log.update({f'aligned_{k}_rows': len(v) for k, v in DS.items()}); log.update({f'aligned_{k}_attack_rate': float(v.y.mean()) for k, v in DS.items()})
for src, dst in [(a_, b_) for a_ in DS for b_ in DS]:
    for s in range(2):
        A_, B_ = DS[src], DS[dst]
        if src == dst: a, ts = train_test_split(np.arange(len(A_)), test_size=.2, stratify=A_.y, random_state=s); Xtr, ytr, Xte, yte = A_[AL].values[a], A_.y.values[a], A_[AL].values[ts], A_.y.values[ts]
        else: Xtr, ytr, Xte, yte = A_[AL].values, A_.y.values, B_[AL].values, B_.y.values
        f = prep(Xtr)
        for nm, m in MK(s).items():
            if nm == 'mlp': continue
            p = m.fit(f(Xtr), ytr).predict_proba(f(Xte))[:, 1]; rows.append(dict(exp=f'X_{src}_to_{dst}' if src != dst else f'X_{src}_in_domain', model=nm, seed=s, **met(yte, p)))
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/ton_cross_all.csv', index=False); json.dump(log, open(f'{OUT}/ton_audit.json', 'w'), indent=1)
pd.set_option('display.width', 200); pd.set_option('display.max_rows', 200)
print(json.dumps(log, indent=1)); print(R.groupby(['exp', 'model'])[['acc', 'bal_acc', 'recall', 'fpr', 'auc']].mean().round(3).to_string())
