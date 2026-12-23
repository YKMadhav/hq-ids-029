"""Sensitivity check for the audit finding that the legacy NetFlow-v2 samples keep feature-level duplicates after the whole-row drop_duplicates in qcommon.py.
Same code as run_ablation.py, except: (1) label-conflict groups are dropped and duplicates are removed on the model features only, (2) only NF_UNSW and NF_CIC18, (3) in-domain evaluation only.
Usage: python3 -I run_ablation_featdedup.py UNSW_DIR NETFLOW_DIR OUT_CSV [n_seeds]"""
import sys, glob, os, time, importlib.util, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score
from xgboost import XGBClassifier
spec = importlib.util.spec_from_file_location('hybrid', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hybrid.py')); H = importlib.util.module_from_spec(spec); spec.loader.exec_module(H)
UD, ND, OUT = sys.argv[1:4]; NSEED = int(sys.argv[4]) if len(sys.argv) > 4 else 30; torch.set_num_threads(1)
rd = lambda p: pd.read_csv(p, encoding='utf-8-sig')
tr_ = pd.concat([rd(f) for f in sorted(glob.glob(f'{UD}/*UNSW*part*'))], ignore_index=True); te_ = rd(glob.glob(f'{UD}/*testing-set.csv')[0]); u = pd.concat([tr_, te_], ignore_index=True)
FE = [c for c in tr_.columns if c not in ['id', 'proto', 'service', 'state', 'attack_cat', 'label']]
u = u[~(u.groupby(FE)['label'].transform('nunique') > 1)].drop_duplicates(FE).reset_index(drop=True)
DATA = {'UNSW_orig': (u[FE].values.astype(float), u.label.values)}
for k, key in {'NF_UNSW': 'UNSW-NB15', 'NF_TON': 'ToN-IoT', 'NF_CIC18': 'CSE-CIC-IDS2018'}.items():
    f = sorted(p for p in glob.glob(f'{ND}/*') if key in os.path.basename(p) and p.endswith('-v2_sample.csv'))[0]; d = pd.read_csv(f).drop(columns='sample_weight').drop_duplicates().reset_index(drop=True)
    F_ = [c for c in d.columns if c not in ('Label', 'Attack')]
    d = d[~(d.groupby(F_)['Label'].transform('nunique') > 1)].drop_duplicates(F_).reset_index(drop=True)   # SENSITIVITY: feature-level dedup
    DATA[k] = (d[F_].values.astype(float), d.Label.values)
DATA = {k: v for k, v in DATA.items() if k in ('NF_UNSW', 'NF_CIC18')}   # the two sets that still hold feature-level duplicates
LOG = {k: np.log1p(np.abs(X)) for k, (X, y) in DATA.items()}
def train_eval(mode, Xtr, ytr, seed, evals):
    torch.manual_seed(seed); m = H.Hybrid(Xtr.shape[1], mode, seed); opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=3e-3)
    X, y = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr); g = torch.Generator().manual_seed(seed)
    for ep in range(10):
        m.train(); perm = torch.randperm(len(y), generator=g)
        for i in range(0, len(y), 256):
            b = perm[i:i + 256]
            if len(b) < 8: continue
            opt.zero_grad(); loss = nn.functional.cross_entropy(m(X[b]), y[b]); loss.backward(); opt.step()
    m.eval(); out = {}
    with torch.no_grad():
        for name, (Xe, ye) in evals.items():
            p = torch.softmax(m(torch.tensor(Xe, dtype=torch.float32)), 1)[:, 1].numpy(); out[name] = (roc_auc_score(ye, p), balanced_accuracy_score(ye, p > .5), accuracy_score(ye, p > .5))
    return out, sum(p.numel() for p in m.parameters() if p.requires_grad)
done = set()
if os.path.exists(OUT): d0 = pd.read_csv(OUT); done = set(zip(d0.dataset, d0.seed))
for seed in range(NSEED):
    for ds in DATA:
        if (ds, seed) in done: continue
        t0 = time.time(); X, y = LOG[ds], DATA[ds][1]
        tr, rest = train_test_split(np.arange(len(y)), test_size=.3, stratify=y, random_state=seed); va, ts = train_test_split(rest, test_size=2 / 3, stratify=y[rest], random_state=seed)
        tr = np.random.RandomState(seed).choice(tr, min(20000, len(tr)), replace=False); mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9; zz = lambda A: (A - mu) / sd
        evals = {'in_domain': (zz(X[ts]), y[ts])}
        for o in DATA:
            if False: evals   # in-domain only[f'zeroshot_{o}'] = (zz(LOG[o]), DATA[o][1])
        rows = []
        for mode in ('full', 'frozen', 'bypass'):
            res, npar = train_eval(mode, zz(X[tr]), y[tr], seed, evals)
            for e, (a, b, c) in res.items(): rows.append(dict(dataset=ds, seed=seed, model=mode, eval=e, auc=a, bal_acc=b, acc=c, n_params=npar))
        xg = XGBClassifier(n_estimators=150, max_depth=6, n_jobs=1, random_state=seed, eval_metric='logloss').fit(zz(X[tr]), y[tr])
        for e, (Xe, ye) in evals.items(): p = xg.predict_proba(Xe)[:, 1]; rows.append(dict(dataset=ds, seed=seed, model='xgb', eval=e, auc=roc_auc_score(ye, p), bal_acc=balanced_accuracy_score(ye, p > .5), acc=accuracy_score(ye, p > .5), n_params=-1))
        pd.DataFrame(rows).to_csv(OUT, mode='a', header=not os.path.exists(OUT), index=False); print(f'seed {seed} {ds} {time.time() - t0:.0f}s', flush=True)
