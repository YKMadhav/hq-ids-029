"""In-domain sensitivity: PR-AUC, and the effect of removing capture-testbed features.

Same data, splits and training as the matched-control stage (qcommon.py), five seeds, four
datasets, two feature sets ('all' and 'no_testbed'). Writes one row per dataset, seed,
feature set and model with ROC-AUC, PR-AUC (average precision) and the attack prevalence.
Usage: python3 -I run_testbed_prauc.py OUT_CSV
"""
import os, sys, importlib.util, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier
here = os.path.dirname(os.path.abspath(__file__))
s = importlib.util.spec_from_file_location('qcommon', f'{here}/qcommon.py'); Q = importlib.util.module_from_spec(s); s.loader.exec_module(Q)

OUT = sys.argv[1]
# NetFlow list: as in classical/netflow_cross.py. UNSW list: the eight fields named in the paper.
TESTBED_NF = ['MIN_TTL', 'MAX_TTL', 'TCP_WIN_MAX_IN', 'TCP_WIN_MAX_OUT', 'DNS_QUERY_ID', 'DNS_TTL_ANSWER',
              'FTP_COMMAND_RET_CODE', 'ICMP_TYPE', 'ICMP_IPV4_TYPE']
TESTBED_UNSW = ['sttl', 'dttl', 'swin', 'dwin', 'stcpb', 'dtcpb', 'ct_state_ttl', 'is_sm_ips_ports']


def columns():
    """Feature names in the order qcommon.load() produces the matrices."""
    tr = Q.rd(sorted(Q.glob.glob(f'{Q.UD}/*UNSW*part*'))[0])
    names = {'UNSW_orig': [c for c in tr.columns if c not in ['id', 'proto', 'service', 'state', 'attack_cat', 'label']]}
    for k, key in {'NF_UNSW': 'UNSW-NB15', 'NF_TON': 'ToN-IoT', 'NF_CIC18': 'CSE-CIC-IDS2018'}.items():
        head = pd.read_csv(Q.nf2_legacy_file(key), nrows=1).drop(columns='sample_weight')
        names[k] = [c for c in head.columns if c not in ('Label', 'Attack')]
    return names


D, LOG = Q.load(); NAMES = columns()
done = set()
if os.path.exists(OUT):
    d0 = pd.read_csv(OUT); done = set(zip(d0.dataset, d0.seed, d0.features))
for seed in range(5):
    for ds in D:
        y = D[ds][1]; assert D[ds][0].shape[1] == len(NAMES[ds])
        drop = TESTBED_UNSW if ds == 'UNSW_orig' else TESTBED_NF
        for feats in ('all', 'no_testbed'):
            if (ds, seed, feats) in done:
                continue
            keep = [i for i, c in enumerate(NAMES[ds]) if feats == 'all' or c not in drop]
            X = LOG[ds][:, keep]
            tr, _, ts = Q.split(y, seed); mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
            Xtr, Xte = (X[tr] - mu) / sd, (X[ts] - mu) / sd
            probs = {}
            for mode in ('full', 'bypass', 'classical'):
                res, _ = Q.train_eval(mode, Xtr, y[tr], seed, {'in_domain': (Xte, y[ts])})
                probs[mode] = res['in_domain'][3]
            xg = XGBClassifier(n_estimators=150, max_depth=6, n_jobs=1, random_state=seed, eval_metric='logloss').fit(Xtr, y[tr])
            probs['xgb'] = xg.predict_proba(Xte)[:, 1]
            rows = [dict(dataset=ds, seed=seed, features=feats, n_features=len(keep), model=m,
                         auc=roc_auc_score(y[ts], p), pr_auc=average_precision_score(y[ts], p),
                         prevalence=float(y[ts].mean())) for m, p in probs.items()]
            pd.DataFrame(rows).to_csv(OUT, mode='a', header=not os.path.exists(OUT), index=False)
            print(ds, seed, feats, 'done', flush=True)
