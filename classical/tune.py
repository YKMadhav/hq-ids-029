"""Equal-budget tuning on official UNSW *training* rows only.

``N_TRIALS`` random-search trials per model are selected on a validation split
drawn only from the official training partition.  The official testing partition
is read solely after selection, for the single final ``B_official`` evaluation.
This separation is deliberate: an earlier version concatenated the two official
partitions before tuning, so its ``B_official`` table was exploratory and must
not be used as confirmatory evidence.

The secondary ``A_train_internal`` score is an internal hold-out from official
training rows, not a substitute for the official test result.
Usage: python3 -I tune.py DATA_DIR OUT_DIR"""
import sys, glob, json, os, time, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, ParameterSampler
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, AdaBoostClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score, f1_score, recall_score, confusion_matrix
from scipy.stats import loguniform, randint, uniform
from xgboost import XGBClassifier
D, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
N_TRIALS, SUB, SEED = 10, 40000, 0
rd = lambda p: pd.read_csv(p, encoding='utf-8-sig')
train_files = sorted(glob.glob(f'{D}/*training-set.csv')) or sorted(glob.glob(f'{D}/*UNSW*part*'))
test_files = sorted(glob.glob(f'{D}/*testing-set.csv'))
if not train_files or not test_files:
    raise FileNotFoundError("Need official UNSW training and testing CSVs in DATA_DIR")
tr = pd.concat([rd(f) for f in train_files], ignore_index=True)
te = rd(test_files[0])
FEAT = [c for c in tr.columns if c not in ['id','proto','service','state','attack_cat','label']]
def dedupe(df):
    df = df[~(df.groupby(FEAT)['label'].transform('nunique') > 1)]; return df.drop_duplicates(FEAT).reset_index(drop=True)
trd, ted = dedupe(tr), dedupe(te)
k = lambda d: pd.util.hash_pandas_object(d[FEAT].round(6), index=False)
# Remove cross-partition feature twins from both sides.  The test partition is
# never used to select hyperparameters; its hashes only enforce disjointness.
trd = trd[~k(trd).isin(set(k(ted)))].reset_index(drop=True)
ted = ted[~k(ted).isin(set(k(trd)))].reset_index(drop=True)
pool = trd
X, y = pool[FEAT].values.astype(float), pool.label.values
def prep_fit(Xtr):
    cols = (Xtr.min(0) >= 0) & (pd.DataFrame(Xtr).skew().values > 1); f = lambda A: np.where(cols, np.log1p(np.abs(A)), A)
    sc = StandardScaler().fit(f(Xtr)); return lambda A: sc.transform(f(A))
SP = {
 'dt': (lambda **p: DecisionTreeClassifier(random_state=SEED, **p), dict(max_depth=randint(3, 30), min_samples_leaf=randint(1, 30))),
 'logreg': (lambda **p: LogisticRegression(max_iter=3000, **p), dict(C=loguniform(1e-3, 1e2))),
 'knn': (lambda **p: KNeighborsClassifier(n_jobs=2, **p), dict(n_neighbors=randint(3, 40), weights=['uniform', 'distance'])),
 'gnb': (lambda **p: GaussianNB(**p), dict(var_smoothing=loguniform(1e-11, 1e-3))),
 'rf': (lambda **p: RandomForestClassifier(n_jobs=2, random_state=SEED, **p), dict(n_estimators=randint(60, 200), max_depth=randint(6, 40), min_samples_leaf=randint(1, 10), max_features=uniform(0.2, 0.6))),
 'extratrees': (lambda **p: ExtraTreesClassifier(n_jobs=2, random_state=SEED, **p), dict(n_estimators=randint(60, 200), max_depth=randint(6, 40), min_samples_leaf=randint(1, 10), max_features=uniform(0.2, 0.6))),
 'histgb': (lambda **p: HistGradientBoostingClassifier(random_state=SEED, **p), dict(learning_rate=loguniform(.03, .3), max_iter=randint(100, 400), max_leaf_nodes=randint(15, 80), l2_regularization=loguniform(1e-4, 10))),
 'adaboost': (lambda **p: AdaBoostClassifier(random_state=SEED, **p), dict(n_estimators=randint(50, 250), learning_rate=loguniform(.05, 1.5))),
 'xgb': (lambda **p: XGBClassifier(n_jobs=2, random_state=SEED, eval_metric='logloss', **p), dict(n_estimators=randint(100, 400), max_depth=randint(3, 10), learning_rate=loguniform(.03, .3), subsample=uniform(.6, .4), colsample_bytree=uniform(.5, .5))),
 'mlp': (lambda **p: MLPClassifier(max_iter=200, early_stopping=True, random_state=SEED, **p), dict(hidden_layer_sizes=[(32,), (64, 32), (128, 64), (64, 64, 32)], alpha=loguniform(1e-6, 1e-2), learning_rate_init=loguniform(1e-4, 1e-2))),
}
def met(y, p):
    yh = (p >= .5).astype(int); tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return dict(acc=accuracy_score(y, yh), bal_acc=balanced_accuracy_score(y, yh), recall=recall_score(y, yh), fpr=fp/(fp+tn), f1=f1_score(y, yh), auc=roc_auc_score(y, p))
idx = np.arange(len(pool))
a, tmp = train_test_split(idx, test_size=.3, stratify=y, random_state=SEED)
va, ts = train_test_split(tmp, test_size=2/3, stratify=y[tmp], random_state=SEED)
sub = np.random.RandomState(SEED).choice(a, min(SUB, len(a)), replace=False)
assert not (set(map(tuple, X[a].round(6))) & set(map(tuple, X[ts].round(6))))
assert not (set(k(trd)) & set(k(ted))), "official train/test overlap survived filtering"
rows, best = [], {}
for name, (mk, space) in SP.items():
    t0 = time.time(); f = prep_fit(X[sub]); Xs, Xv = f(X[sub]), f(X[va]); trials = []
    for i, p in enumerate(ParameterSampler(space, N_TRIALS, random_state=SEED)):
        p = {kk: (v.item() if hasattr(v, 'item') else v) for kk, v in p.items()}
        try: m = mk(**p).fit(Xs, y[sub]); auc = roc_auc_score(y[va], m.predict_proba(Xv)[:, 1])
        except Exception as e: auc = -1
        trials.append((auc, p))
    bauc, bp = max(trials, key=lambda t: t[0]); default_p = {}
    best[name] = dict(params=bp, val_auc=bauc, all_trial_val_auc=[round(t[0], 4) for t in trials])
    for tag, p in [('default', default_p), ('tuned', bp)]:
        f = prep_fit(X[a]); m = mk(**p).fit(f(X[a]), y[a]); rows.append(dict(model=name, setting=tag, protocol='A_train_internal', **met(y[ts], m.predict_proba(f(X[ts]))[:, 1])))
        f = prep_fit(trd[FEAT].values.astype(float)); m = mk(**p).fit(f(trd[FEAT].values.astype(float)), trd.label.values)
        rows.append(dict(model=name, setting=tag, protocol='B_official', **met(ted.label.values, m.predict_proba(f(ted[FEAT].values.astype(float)))[:, 1])))
    print(name, 'done', round(time.time() - t0), 's', 'val_auc', round(bauc, 4), flush=True)
    pd.DataFrame(rows).to_csv(f'{OUT}/tuned_vs_default.csv', index=False); json.dump(best, open(f'{OUT}/best_params.json', 'w'), indent=1, default=str)
