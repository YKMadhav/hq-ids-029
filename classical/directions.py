"""Directions 1,2,3,5,6,7 in one reproducible script.
Usage: python3 -I directions.py DATA_DIR OUT_DIR STAGE   (STAGE in unsup|thresh|extra|artifact|seeds)"""
import sys, glob, json, os, time, pickle, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA, QuadraticDiscriminantAnalysis as QDA
from sklearn.svm import SVC, LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (RandomForestClassifier, HistGradientBoostingClassifier, StackingClassifier, VotingClassifier, IsolationForest)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import OneClassSVM
from sklearn.cluster import MiniBatchKMeans
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score, recall_score, confusion_matrix, roc_curve
from xgboost import XGBClassifier
D, OUT, STAGE = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(OUT, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
BP = json.load(open(f'{HERE}/tuning/best_params.json'))
def P(n):
    p = dict(BP[n]['params']);
    if 'hidden_layer_sizes' in p and isinstance(p['hidden_layer_sizes'], (list, str)): p['hidden_layer_sizes'] = tuple(json.loads(p['hidden_layer_sizes'].replace('(', '[').replace(')', ']').replace(',]', ']')) if isinstance(p['hidden_layer_sizes'], str) else p['hidden_layer_sizes'])
    return p
rd = lambda p: pd.read_csv(p, encoding='utf-8-sig')
# Accept either staged ``UNSW*_part*`` shards or the official training CSV.
# The latter is the reproducible path for the corrected official-split tuning.
train_files = sorted(glob.glob(f'{D}/*training-set.csv')) or sorted(glob.glob(f'{D}/*UNSW*part*'))
test_files = sorted(glob.glob(f'{D}/*testing-set.csv'))
if not train_files or not test_files:
    raise FileNotFoundError("Need official UNSW training and testing CSVs in DATA_DIR")
tr = pd.concat([rd(f) for f in train_files], ignore_index=True)
te = rd(test_files[0])
FEAT = [c for c in tr.columns if c not in ['id', 'proto', 'service', 'state', 'attack_cat', 'label']]
def dedupe(df):
    df = df[~(df.groupby(FEAT)['label'].transform('nunique') > 1)]; return df.drop_duplicates(FEAT).reset_index(drop=True)
pool = dedupe(pd.concat([tr, te], ignore_index=True)); X, y, cat = pool[FEAT].values.astype(float), pool.label.values, pool.attack_cat.values
trd, ted = dedupe(tr), dedupe(te); k = lambda d: pd.util.hash_pandas_object(d[FEAT].round(6), index=False); ted = ted[~k(ted).isin(set(k(trd)))].reset_index(drop=True)
XB, yB, XBt, yBt = trd[FEAT].values.astype(float), trd.label.values, ted[FEAT].values.astype(float), ted.label.values
def split(s):
    a, tmp = train_test_split(np.arange(len(pool)), test_size=.3, stratify=y, random_state=s)
    va, ts = train_test_split(tmp, test_size=2 / 3, stratify=y[tmp], random_state=s); return a, va, ts
def prep_fit(Xtr):
    cols = (Xtr.min(0) >= 0) & (pd.DataFrame(Xtr).skew().values > 1); f = lambda A: np.where(cols, np.log1p(np.abs(A)), A)
    sc = StandardScaler().fit(f(Xtr)); return lambda A: sc.transform(f(A))
def rec_at_fpr(yt, s, fpr):  # threshold from the benign scores of yt itself (oracle-free: only used where stated)
    thr = np.quantile(s[yt == 0], 1 - fpr); return recall_score(yt, (s > thr).astype(int))
def thr_from(sval, yval, fpr): return np.quantile(sval[yval == 0], 1 - fpr)
def ev(yt, s, thr): yh = (s > thr).astype(int); tn, fp, fn, tp = confusion_matrix(yt, yh, labels=[0, 1]).ravel(); return dict(recall=tp / (tp + fn), fpr=fp / (fp + tn))
XG = lambda s=0, **o: XGBClassifier(n_jobs=2, random_state=s, eval_metric='logloss', **{**P('xgb'), **o})
rows = []; S = 0
a, va, ts = split(S)

if STAGE == 'unsup':   # D1: trained on benign only (anomaly) / few labels (semi-supervised)
    f = prep_fit(X[a][y[a] == 0]); ben = f(X[a][y[a] == 0]); rng = np.random.RandomState(0); bsub = ben[rng.choice(len(ben), 20000, replace=False)]
    sets = {'A_test': (X[ts], y[ts]), 'B_official': (XBt, yBt)}
    det = {}
    iso = IsolationForest(n_estimators=200, random_state=0, n_jobs=2).fit(bsub); det['isolation_forest'] = lambda Z: -iso.score_samples(Z)
    oc = OneClassSVM(nu=0.05, gamma='scale').fit(bsub[:8000]); det['oneclass_svm'] = lambda Z: -oc.score_samples(Z)
    km = MiniBatchKMeans(16, random_state=0, n_init=3).fit(bsub); det['kmeans_dist'] = lambda Z: km.transform(Z).min(1)
    gm = GaussianMixture(8, covariance_type='diag', random_state=0).fit(bsub); det['gmm_nll'] = lambda Z: -gm.score_samples(Z)
    pc = PCA(10).fit(bsub); det['pca_recon'] = lambda Z: ((Z - pc.inverse_transform(pc.transform(Z))) ** 2).sum(1)
    mlp = MLPRegressor(hidden_layer_sizes=(32, 8, 32), max_iter=60, random_state=0).fit(bsub, bsub); det['autoencoder_recon'] = lambda Z: ((Z - mlp.predict(Z)) ** 2).sum(1)
    vb = f(X[va][y[va] == 0])
    for n, sc in det.items():
        sv = sc(vb);
        for pn, (Xt, yt) in sets.items():
            s = sc(f(Xt)); r = dict(group='unsupervised_benign_only', model=n, protocol=pn, auc=roc_auc_score(yt, s))
            for fp in (.01, .05): r.update({f'recall@val{int(fp*100)}%': ev(yt, s, np.quantile(sv, 1 - fp))['recall'], f'fpr_actual@{int(fp*100)}%': ev(yt, s, np.quantile(sv, 1 - fp))['fpr']})
            rows.append(r)
    for frac in (.005, .01, .05, .2):   # semi-supervised: small labelled fraction
        for pn, (Xtr_, ytr_, Xt, yt) in {'A_test': (X[a], y[a], X[ts], y[ts]), 'B_official': (XB, yB, XBt, yBt)}.items():
            i, _ = train_test_split(np.arange(len(ytr_)), train_size=frac, stratify=ytr_, random_state=0)
            m = XG().fit(Xtr_[i], ytr_[i]); s = m.predict_proba(Xt)[:, 1]
            rows.append(dict(group='few_label_xgb', model=f'xgb_{frac:.1%}_labels', protocol=pn, auc=roc_auc_score(yt, s), recall=recall_score(yt, s > .5), n_labels=len(i)))

if STAGE == 'thresh':  # D2: operating points; threshold chosen on validation benign only
    for n, mk, usef in [('xgb', lambda: XG(), False), ('rf', lambda: RandomForestClassifier(n_jobs=2, random_state=0, **P('rf')), False)]:
        m = mk().fit(X[a], y[a]); sv = m.predict_proba(X[va])[:, 1]
        mB = mk().fit(XB, yB); svB = None
        trB, vB = train_test_split(np.arange(len(yB)), test_size=.15, stratify=yB, random_state=0); mB = mk().fit(XB[trB], yB[trB]); svB = mB.predict_proba(XB[vB])[:, 1]
        for pn, mm, sval, yval, Xt, yt in [('A_test', m, sv, y[va], X[ts], y[ts]), ('B_official', mB, svB, yB[vB], XBt, yBt)]:
            s = mm.predict_proba(Xt)[:, 1]
            rows.append(dict(model=n, protocol=pn, rule='fixed_0.5', auc=roc_auc_score(yt, s), **ev(yt, s, .5)))
            for fp in (.01, .05):
                rows.append(dict(model=n, protocol=pn, rule=f'thr_from_val_benign_{int(fp*100)}%', auc=roc_auc_score(yt, s), **ev(yt, s, thr_from(sval, yval, fp))))
                rows.append(dict(model=n, protocol=pn, rule=f'ORACLE_thr_on_test_{int(fp*100)}%', auc=roc_auc_score(yt, s), **ev(yt, s, thr_from(s, yt, fp))))

if STAGE == 'extra':   # D3 + D7: more classical families, stacking, cost
    f = prep_fit(X[a]); Z, Zt = f(X[a]), f(X[ts]); ZB = prep_fit(XB);
    rng = np.random.RandomState(0); sub = rng.choice(len(a), 20000, replace=False)
    def mdl():
        return {'lda': LDA(), 'qda': QDA(reg_param=0.1), 'linear_svm_cal': CalibratedClassifierCV(LinearSVC(C=1, max_iter=5000), cv=3),
                'rbf_svm_20k': SVC(C=10, gamma='scale', probability=True, random_state=0),
                'voting_soft': VotingClassifier([('x', XG()), ('r', RandomForestClassifier(n_jobs=2, random_state=0, **P('rf'))), ('h', HistGradientBoostingClassifier(random_state=0, **P('histgb')))], voting='soft'),
                'stacking': StackingClassifier([('x', XG()), ('r', RandomForestClassifier(n_jobs=2, random_state=0, **P('rf'))), ('m', MLPClassifier(max_iter=200, early_stopping=True, random_state=0, **P('mlp'))), ('l', LogisticRegression(max_iter=3000))], final_estimator=LogisticRegression(), cv=3, n_jobs=1)}
    for n, m in mdl().items():
        t0 = time.time(); Zf, yf = (Z[sub], y[a][sub]) if 'rbf' in n else (Z, y[a]); m.fit(Zf, yf); ft = time.time() - t0
        t0 = time.time(); s = m.predict_proba(Zt)[:, 1]; lat = (time.time() - t0) / len(Zt) * 1e6
        r = dict(model=n, protocol='A_test', acc=accuracy_score(y[ts], s > .5), auc=roc_auc_score(y[ts], s), fit_s=ft, us_per_flow=lat, size_kb=len(pickle.dumps(m)) / 1024)
        fB = prep_fit(XB); mB = mdl()[n];
        if 'rbf' in n: ii = rng.choice(len(XB), 20000, replace=False); mB.fit(fB(XB)[ii], yB[ii])
        else: mB.fit(fB(XB), yB)
        sB = mB.predict_proba(fB(XBt))[:, 1]; r.update(accB=accuracy_score(yBt, sB > .5), aucB=roc_auc_score(yBt, sB)); rows.append(r); print(n, r, flush=True)
    for n, m in {'xgb': XG(), 'rf': RandomForestClassifier(n_jobs=2, random_state=0, **P('rf')), 'histgb': HistGradientBoostingClassifier(random_state=0, **P('histgb')), 'mlp': MLPClassifier(max_iter=200, early_stopping=True, random_state=0, **P('mlp')), 'logreg': LogisticRegression(max_iter=3000, **P('logreg'))}.items():
        t0 = time.time(); m.fit(Z, y[a]); ft = time.time() - t0; t0 = time.time(); s = m.predict_proba(Zt)[:, 1]; lat = (time.time() - t0) / len(Zt) * 1e6
        rows.append(dict(model=n, protocol='A_test', acc=accuracy_score(y[ts], s > .5), auc=roc_auc_score(y[ts], s), fit_s=ft, us_per_flow=lat, size_kb=len(pickle.dumps(m)) / 1024))

if STAGE == 'artifact':  # D5: are testbed artifacts driving detection?
    ART = ['sttl', 'dttl', 'ct_state_ttl', 'swin', 'dwin', 'stcpb', 'dtcpb']
    groups = {'all_features': [], 'drop_ttl_window_seq(7)': ART, 'drop_ct_*_counters': [c for c in FEAT if c.startswith('ct_')], 'drop_both': ART + [c for c in FEAT if c.startswith('ct_')]}
    for gn, drop in groups.items():
        keep = [i for i, c in enumerate(FEAT) if c not in drop]
        for pn, (Xtr_, ytr_, Xt, yt) in {'A_test': (X[a], y[a], X[ts], y[ts]), 'B_official': (XB, yB, XBt, yBt)}.items():
            m = XG().fit(Xtr_[:, keep], ytr_); s = m.predict_proba(Xt[:, keep])[:, 1]
            rows.append(dict(setting=gn, n_feat=len(keep), protocol=pn, acc=accuracy_score(yt, s > .5), auc=roc_auc_score(yt, s)))
    m = XG().fit(X[a], y[a]); sub = np.random.RandomState(0).choice(len(ts), 8000, replace=False)
    pi = permutation_importance(m, X[ts][sub], y[ts][sub], scoring='roc_auc', n_repeats=5, random_state=0, n_jobs=1)
    json.dump(dict(sorted({FEAT[i]: float(pi.importances_mean[i]) for i in range(len(FEAT))}.items(), key=lambda kv: -kv[1])[:15]), open(f'{OUT}/permutation_importance_top15.json', 'w'), indent=1)

if STAGE == 'seeds':   # D6: 5 seeds, CIs, paired tests
    from scipy.stats import wilcoxon
    mk = {'xgb': lambda s: XG(s), 'rf': lambda s: RandomForestClassifier(n_jobs=2, random_state=s, **P('rf')), 'histgb': lambda s: HistGradientBoostingClassifier(random_state=s, **P('histgb')),
          'mlp': lambda s: MLPClassifier(max_iter=200, early_stopping=True, random_state=s, **P('mlp')), 'logreg': lambda s: LogisticRegression(max_iter=3000, **P('logreg'))}
    for s in range(5):
        a, va, ts = split(s); f = prep_fit(X[a])
        for n, m in mk.items():
            p = m(s).fit(f(X[a]), y[a]).predict_proba(f(X[ts]))[:, 1]; rows.append(dict(model=n, seed=s, acc=accuracy_score(y[ts], p > .5), auc=roc_auc_score(y[ts], p), bal_acc=balanced_accuracy_score(y[ts], p > .5)))
        print('seed', s, flush=True)
    R = pd.DataFrame(rows); out = {}
    for n in mk:
        v = R[R.model == n].acc.values; out[n] = dict(mean=v.mean(), sd=v.std(ddof=1), ci95=[v.mean() - 2.776 * v.std(ddof=1) / np.sqrt(5), v.mean() + 2.776 * v.std(ddof=1) / np.sqrt(5)])
    xa = R[R.model == 'xgb'].acc.values;
    for n in ('rf', 'histgb', 'mlp', 'logreg'):
        d = xa - R[R.model == n].acc.values; out[f'xgb_minus_{n}'] = dict(mean_diff=d.mean(), all_seeds_positive=bool((d > 0).all()), note='n=5 seeds: exact Wilcoxon min p=0.0625, cannot reach 0.05')
    json.dump(out, open(f'{OUT}/seed_ci.json', 'w'), indent=1, default=float)

pd.DataFrame(rows).to_csv(f'{OUT}/{STAGE}.csv', index=False); print(pd.DataFrame(rows).round(3).to_string())
