import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0,'/tmp/hq-ids-029/quantum'); os.environ['HQIDS_CLASSICAL_RAW']='/tmp/hq-ids-029/data_external/classical_raw'; os.environ['HQIDS_NF2_LEGACY']='/tmp/hq-ids-029/data_external/nf2_legacy'
import qcommon as Q
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score
D, LOG = Q.load(); ds='NF_UNSW'; X, y = LOG[ds], D[ds][1]; out=[]
def run(seed, shuffle, modes):
    tr, va, ts = Q.split(y, seed); mu, sd = X[tr].mean(0), X[tr].std(0)+1e-9; zz=lambda A:(A-mu)/sd
    ytr = y[tr].copy()
    if shuffle: ytr = np.random.RandomState(1000+seed).permutation(ytr)
    ev={'in_domain':(zz(X[ts]),y[ts])}
    for m in modes:
        res,_=Q.train_eval(m, zz(X[tr]), ytr, seed, ev); out.append(dict(seed=seed, shuffle=shuffle, model=m, auc=res['in_domain'][0], bal_acc=res['in_domain'][1]))
    xg=XGBClassifier(n_estimators=150,max_depth=6,n_jobs=1,random_state=seed,eval_metric='logloss').fit(zz(X[tr]),ytr)
    out.append(dict(seed=seed, shuffle=shuffle, model='xgb', auc=roc_auc_score(y[ts], xg.predict_proba(zz(X[ts]))[:,1]), bal_acc=float('nan')))
    print(out[-1], flush=True)
run(0, True, ['full','bypass','classical'])              # E2: labels shuffled -> chance
for s in (100,101,102): run(s, False, ['full','bypass','classical','mlp'])   # E1: unseen seeds
pd.DataFrame(out).to_csv('/tmp/claude-0/-home-claude/1d7f3756-1e16-5fae-ab6b-7db94eb55aea/scratchpad/chk/adv_out.csv', index=False); print('DONE')
