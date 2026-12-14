"""Direction 1 (NetFlow retest): identical 39-feature NetFlow-v2 schema across UNSW-NB15, TON_IoT, CSE-CIC-IDS2018.
Usage: python3 -I netflow_cross.py DIR_WITH_3_SAMPLES OUT_DIR
Inputs are stratified SAMPLES (<=28MB each, IP/port columns already removed) produced by make_samples.py.
Steps: exact-dup removal -> single-feature screen -> in-domain -> 3x3 zero-shot (raw / per-dataset zscore / drop-testbed features)
-> multi-source -> few-label adaptation with threshold calibration.
"""
import sys, glob, json, os, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from xgboost import XGBClassifier
D, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True)
NAMES = {'UNSW': 'UNSW-NB15', 'TON': 'ToN-IoT', 'CIC18': 'CSE-CIC-IDS2018'}
DS, log = {}, {}
for k, key in NAMES.items():
    f = sorted(p for p in glob.glob(f'{D}/*') if key in os.path.basename(p) and p.endswith('-v2_sample.csv'))[0]; d = pd.read_csv(f)
    n0 = len(d); d = d.drop(columns='sample_weight').drop_duplicates().reset_index(drop=True); DS[k] = d
    log[k] = dict(rows_in_sample=n0, rows_after_dedup=len(d), attack_rate_after_dedup=float(d.Label.mean()))
FEAT = [c for c in DS['TON'].columns if c not in ('Label', 'Attack')]; log['n_features'] = len(FEAT)
# single-feature AUC screen: leakage / shortcut detector
scr = {}
for k, d in DS.items():
    a = {c: max(roc_auc_score(d.Label, d[c]), 1 - roc_auc_score(d.Label, d[c])) for c in FEAT if d[c].nunique() > 1}; scr[k] = dict(sorted(a.items(), key=lambda kv: -kv[1])[:6])
log['single_feature_auc_top6'] = scr
def X_(d, cols): return np.log1p(np.abs(d[cols].values.astype(float)))
MK = {'logreg': lambda s: LogisticRegression(max_iter=2000), 'rf': lambda s: RandomForestClassifier(150, n_jobs=2, min_samples_leaf=2, random_state=s),
      'xgb': lambda s: XGBClassifier(n_estimators=200, max_depth=6, learning_rate=.1, subsample=.8, n_jobs=2, random_state=s, eval_metric='logloss')}
def z(X): return (X - X.mean(0)) / (X.std(0) + 1e-9)
def cap(X, y, n, s): i = np.random.RandomState(s).choice(len(y), min(n, len(y)), replace=False); return X[i], y[i]
def thr_conf(sb, a): n = len(sb); k = int(np.ceil((n + 1) * (1 - a))); return np.sort(sb)[min(k, n) - 1] if n else 1.0
rows = []
def rec(exp, src, dst, nm, s, y, p, thr=.5):
    yh = p > thr; rows.append(dict(exp=exp, src=src, dst=dst, model=nm, seed=s, auc=roc_auc_score(y, p), bal_acc=balanced_accuracy_score(y, yh), recall=float(yh[y == 1].mean()), fpr=float(yh[y == 0].mean())))
# artifact features: TTL / window / retransmission / packet-size bins are exporter- or testbed-specific candidates
TESTBED = ['MIN_TTL', 'MAX_TTL', 'TCP_WIN_MAX_IN', 'TCP_WIN_MAX_OUT', 'DNS_QUERY_ID', 'DNS_TTL_ANSWER', 'FTP_COMMAND_RET_CODE', 'ICMP_TYPE', 'ICMP_IPV4_TYPE']
SAFE = [c for c in FEAT if c not in TESTBED]
for s in range(3):
    for a in DS:
        d = DS[a]; y = d.Label.values; tr, ts = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=s); X = X_(d, FEAT); mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        for nm, mk in MK.items(): rec('in_domain', a, a, nm, s, y[ts], mk(s).fit((X[tr] - mu) / sd, y[tr]).predict_proba((X[ts] - mu) / sd)[:, 1])
        for b in DS:
            if a == b: continue
            B = DS[b]; yb = B.Label.values
            for variant, cols in [('raw', FEAT), ('zscore', FEAT), ('zscore_no_testbed_feats', SAFE)]:
                Xa, Xb = X_(d, cols), X_(B, cols)
                if variant == 'raw': mu2, sd2 = Xa.mean(0), Xa.std(0) + 1e-9; Xa, Xb = (Xa - mu2) / sd2, (Xb - mu2) / sd2
                else: Xa, Xb = z(Xa), z(Xb)
                Xa_, ya_ = cap(Xa, y, 60000, s)
                for nm, mk in MK.items(): rec(f'zeroshot_{variant}', a, b, nm, s, yb, mk(s).fit(Xa_, ya_).predict_proba(Xb)[:, 1])
            # few labels from target + calibrated threshold (half fit, half calibrate), evaluated on the remaining target flows
            Xa, Xb = z(X_(d, FEAT)), z(X_(B, FEAT)); Xa_, ya_ = cap(Xa, y, 60000, s)
            for k in (100, 1000):
                ti, rest = train_test_split(np.arange(len(yb)), train_size=k, stratify=yb, random_state=s); tf, tc = train_test_split(ti, test_size=.5, stratify=yb[ti], random_state=s)
                w = np.r_[np.ones(len(ya_)), np.full(len(tf), len(ya_) / len(tf) * .5)]
                for nm in ('xgb', 'rf'):
                    m = MK[nm](s)
                    try: m.fit(np.r_[Xa_, Xb[tf]], np.r_[ya_, yb[tf]], sample_weight=w)
                    except TypeError: m.fit(np.r_[Xa_, Xb[tf]], np.r_[ya_, yb[tf]])
                    pc, pt = m.predict_proba(Xb[tc])[:, 1], m.predict_proba(Xb[rest])[:, 1]; rec(f'fewlabel_{k}_thr0.5', a, b, nm, s, yb[rest], pt)
                    rec(f'fewlabel_{k}_calib1%FPR', a, b, nm, s, yb[rest], pt, thr_conf(pc[yb[tc] == 0], .01)); rec(f'fewlabel_{k}_calib5%FPR', a, b, nm, s, yb[rest], pt, thr_conf(pc[yb[tc] == 0], .05))
    for b in DS:   # multi-source
        srcs = [k for k in DS if k != b]; parts = [cap(z(X_(DS[k], FEAT)), DS[k].Label.values, 30000, s) for k in srcs]; Xa = np.vstack([p[0] for p in parts]); ya = np.concatenate([p[1] for p in parts]); Xb = z(X_(DS[b], FEAT))
        for nm, mk in MK.items(): rec('multisource_zscore', '+'.join(srcs), b, nm, s, DS[b].Label.values, mk(s).fit(Xa, ya).predict_proba(Xb)[:, 1])
R = pd.DataFrame(rows); R.to_csv(f'{OUT}/netflow_cross_all.csv', index=False); json.dump(log, open(f'{OUT}/netflow_audit.json', 'w'), indent=1)
pd.set_option('display.width', 220); pd.set_option('display.max_rows', 300)
print(json.dumps(log, indent=1)); print(R.groupby(['exp', 'model'])[['auc', 'bal_acc', 'recall', 'fpr']].mean().round(3).to_string())
print(R[R.model == 'xgb'].pivot_table(index='exp', columns=['src', 'dst'], values='auc').round(2).to_string())
