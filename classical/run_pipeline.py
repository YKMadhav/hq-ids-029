"""Classical-only, leakage-audited IDS baseline (branch classical-from-scratch).
Usage: python3 -I run_pipeline.py DATA_DIR OUT_DIR
Steps: pool official UNSW-NB15 train+test -> drop id/metadata -> exact-duplicate removal
(rows with conflicting labels dropped) -> stratified 70/10/20 split -> leakage audit ->
5 classical models x 5 seeds -> official-split protocol -> leave-one-family-out ->
zero-shot UNSW->CIC on 12 aligned features.
"""
import sys, glob, json, os, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (roc_auc_score, balanced_accuracy_score, f1_score, matthews_corrcoef,
                             accuracy_score, recall_score, precision_score, confusion_matrix)
from xgboost import XGBClassifier

D, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
SEEDS = [0, 1, 2]
META = ['id', 'proto', 'service', 'state', 'attack_cat', 'label']
def rd(p): return pd.read_csv(p, encoding='utf-8-sig')
tr = pd.concat([rd(f) for f in sorted(glob.glob(f'{D}/*UNSW*part*'))], ignore_index=True)
te = rd(glob.glob(f'{D}/*testing-set.csv')[0])
FEAT = [c for c in tr.columns if c not in META]
log = {'raw_train': len(tr), 'raw_test': len(te), 'n_features': len(FEAT), 'features': FEAT}

def dedupe(df):
    n0 = len(df)
    conflict = df.groupby(FEAT)['label'].transform('nunique') > 1
    df = df[~conflict]; n1 = len(df)
    df = df.drop_duplicates(FEAT); return df.reset_index(drop=True), n0 - n1, n1 - len(df)

# ---- Protocol A: pooled, deduplicated, random stratified split -------------------
pool = pd.concat([tr.assign(src='train'), te.assign(src='test')], ignore_index=True)
pool, nconf, ndup = dedupe(pool)
log.update(pooled_raw=len(tr) + len(te), conflicting_label_rows=int(nconf), exact_dups_removed=int(ndup), pooled_clean=len(pool), attack_rate=float(pool.label.mean()))
X, y, cat = pool[FEAT].values.astype(float), pool.label.values, pool.attack_cat.values

def models(seed):
    return {
        'stump(sttl)': None,
        'logreg': LogisticRegression(max_iter=2000, C=1.0),
        'rf': RandomForestClassifier(120, n_jobs=-1, random_state=seed),
        'xgb': XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8, n_jobs=-1, random_state=seed, eval_metric='logloss'),
        'mlp': MLPClassifier((64, 32), max_iter=200, early_stopping=True, random_state=seed),
    }
def prep_fit(Xtr):  # log1p on non-negative skewed cols, scaler fit on TRAIN ONLY
    nn = (Xtr.min(0) >= 0); sk = pd.DataFrame(Xtr).skew().values > 1; cols = nn & sk
    def f(A): A = A.copy(); A[:, cols] = np.log1p(A[:, cols]); return A
    sc = StandardScaler().fit(f(Xtr)); return lambda A: sc.transform(f(A))
def met(y, p, thr=.5):
    yh = (p >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return dict(acc=accuracy_score(y, yh), bal_acc=balanced_accuracy_score(y, yh), recall=recall_score(y, yh), precision=precision_score(y, yh, zero_division=0),
                f1=f1_score(y, yh), fpr=fp / max(fp + tn, 1), mcc=matthews_corrcoef(y, yh), auc=roc_auc_score(y, p))
def fit_predict(name, m, Xtr, ytr, Xte, sttl_idx):
    if name.startswith('stump'):
        m = DecisionTreeClassifier(max_depth=1).fit(Xtr[:, [sttl_idx]], ytr); return m.predict_proba(Xte[:, [sttl_idx]])[:, 1]
    f = prep_fit(Xtr); m.fit(f(Xtr), ytr); return m.predict_proba(f(Xte))[:, 1]
STTL = FEAT.index('sttl'); rows = []
for s in SEEDS:
    idx = np.arange(len(pool))
    a, tmp = train_test_split(idx, test_size=.30, stratify=y, random_state=s)
    va, ts = train_test_split(tmp, test_size=2 / 3, stratify=y[tmp], random_state=s)
    # leakage audit
    K = lambda i: set(map(tuple, X[i].round(6)))
    ov = len(K(a) & K(ts)); assert ov == 0, f'feature-vector overlap train/test = {ov}'
    assert not (set(a) & set(ts)) and not (set(a) & set(va)) and not (set(va) & set(ts))
    for n, m in models(s).items():
        p = fit_predict(n, m, X[a], y[a], X[ts], STTL); rows.append(dict(protocol='A_pooled_dedup_random', seed=s, model=n, **met(y[ts], p)))
    # label-shuffle control (RF): must be ~0.5 AUC
    ysh = np.random.RandomState(s).permutation(y[a]); p = fit_predict('rf', models(s)['rf'], X[a], ysh, X[ts], STTL)
    rows.append(dict(protocol='A_label_shuffle_control', seed=s, model='rf', **met(y[ts], p)))
log['train_test_feature_overlap_after_dedupe'] = 0
# single-feature AUC screen (leakage / artifact detector)
aucs = {f: max(roc_auc_score(y, X[:, i]), 1 - roc_auc_score(y, X[:, i])) for i, f in enumerate(FEAT)}
log['single_feature_auc_top8'] = dict(sorted(aucs.items(), key=lambda kv: -kv[1])[:8])

# ---- Protocol B: official split, cross-set duplicates removed -----------------------
trd, _, _ = dedupe(tr); ted, _, _ = dedupe(te)
key = lambda d: pd.util.hash_pandas_object(d[FEAT].round(6), index=False)
ted = ted[~key(ted).isin(set(key(trd)))].reset_index(drop=True)
log.update(official_train_clean=len(trd), official_test_clean=len(ted), official_test_prevalence=float(ted.label.mean()), official_train_prevalence=float(trd.label.mean()))
for s in SEEDS:
    for n, m in models(s).items():
        p = fit_predict(n, m, trd[FEAT].values.astype(float), trd.label.values, ted[FEAT].values.astype(float), STTL)
        rows.append(dict(protocol='B_official_split_dedup', seed=s, model=n, **met(ted.label.values, p)))

# ---- Protocol C: leave-one-attack-family-out (unseen attack type), XGB + RF ---------
for fam in ['Fuzzers', 'Exploits', 'DoS', 'Reconnaissance', 'Generic', 'Backdoor', 'Shellcode', 'Analysis']:
    ho = np.where(cat == fam)[0]; ben = np.where(cat == 'Normal')[0]
    rng = np.random.RandomState(0); bh = rng.choice(ben, size=min(len(ben) // 5, max(len(ho), 50)), replace=False)  # held-out benign
    test = np.concatenate([ho, bh]); trn = np.setdiff1d(np.arange(len(pool)), test); trn = trn[cat[trn] != fam]
    for n in ['rf', 'xgb']:
        p = fit_predict(n, models(0)[n], X[trn], y[trn], X[test], STTL); r = met(y[test], p) if len(set(y[test])) > 1 else {}
        r['recall_on_unseen_family'] = float(recall_score(y[test], (p >= .5).astype(int)))
        rows.append(dict(protocol=f'C_leave_out_{fam}', seed=0, model=n, **r))

# ---- Protocol D: zero-shot UNSW -> CIC-IDS2017 on aligned features ---------------------
cic = rd(glob.glob(f'{D}/*cicids*')[0])
dur = cic['Flow Duration'].clip(lower=1) / 1e6; sp, dp = cic['Total Fwd Packets'], cic['Total Backward Packets']
sb, db = cic['Total Length of Fwd Packets'], cic['Total Length of Bwd Packets']
cal = pd.DataFrame(dict(dur=dur, spkts=sp, dpkts=dp, sbytes=sb, dbytes=db, rate=(sp + dp) / dur, sload=sb * 8 / dur, dload=db * 8 / dur,
                        smean=cic['Fwd Packet Length Mean'], dmean=cic['Bwd Packet Length Mean'], sinpkt=cic['Fwd IAT Mean'] / 1e3, dinpkt=cic['Bwd IAT Mean'] / 1e3))
cal = cal.replace([np.inf, -np.inf], np.nan).fillna(0); AL = list(cal.columns); ycic = (cic['Label'] != 'BENIGN').astype(int).values
dd = np.isfinite(cal.values).all(1); keepc = ~cal.duplicated().values; cal, ycic = cal[keepc].reset_index(drop=True), ycic[keepc]
log.update(cic_rows=len(cic), cic_after_dedupe=len(cal), cic_attack_rate=float(ycic.mean()), aligned_features=AL)
Xa = pool[AL].values.astype(float)
for s in SEEDS:
    a, ts = train_test_split(np.arange(len(pool)), test_size=.2, stratify=y, random_state=s)
    for n, m in models(s).items():
        if n.startswith('stump'): m = None
        if n.startswith('stump'):
            continue
        pin = fit_predict(n, m, Xa[a], y[a], Xa[ts], 0); pcic = fit_predict(n, models(s)[n], Xa[a], y[a], cal.values, 0)
        rows.append(dict(protocol='D_aligned_in_domain_UNSW', seed=s, model=n, **met(y[ts], pin)))
        rows.append(dict(protocol='D_zero_shot_UNSW_to_CIC', seed=s, model=n, **met(ycic, pcic)))

R = pd.DataFrame(rows); R.to_csv(f'{OUT}/results_all.csv', index=False)
S = R.groupby(['protocol', 'model'])[['acc', 'bal_acc', 'recall', 'fpr', 'f1', 'mcc', 'auc']].agg(['mean', 'std']).round(4)
S.to_csv(f'{OUT}/results_summary.csv'); json.dump(log, open(f'{OUT}/data_audit.json', 'w'), indent=1, default=float)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
print(json.dumps({k: v for k, v in log.items() if k not in ('features', 'aligned_features')}, indent=1, default=float))
print(R.groupby(['protocol', 'model'])[['acc', 'bal_acc', 'recall', 'fpr', 'f1', 'auc']].mean().round(3))
