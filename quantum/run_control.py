"""Matched classical controls (classical = 12-param cos layer, mlp = 4->8->2 head) with the SAME seeds/splits/inits as run_ablation.py. 30 seeds x 4 datasets.
Also re-runs 'full' for seed 0 of NF_UNSW and checks it reproduces the saved ablation number."""
import sys, os, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import qcommon as Q
OUT = 'results/control_30seeds.csv'; D, LOG = Q.load(); done = set()
if os.path.exists(OUT): d0 = pd.read_csv(OUT); done = set(zip(d0.dataset, d0.seed))
ab = pd.read_csv('results/ablation_30seeds.csv')
for seed in range(int(os.environ.get('HQIDS_N_SEEDS', 30))):   # default 30 = the paper's run; the seed-replication notebook sets 60
    for ds in D:
        if (ds, seed) in done: continue
        X, y = LOG[ds], D[ds][1]; tr, va, ts = Q.split(y, seed); mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9; zz = lambda A: (A - mu) / sd; evals = {'in_domain': (zz(X[ts]), y[ts])}; rows = []
        modes = ('classical', 'mlp') + (('full',) if (seed == 0 and ds == 'NF_UNSW') else ())
        for mode in modes:
            res, npar = Q.train_eval(mode, zz(X[tr]), y[tr], seed, evals)
            if mode == 'full':
                ref = ab[(ab.dataset == ds) & (ab.seed == seed) & (ab.model == 'full') & (ab['eval'] == 'in_domain')].auc.iloc[0]; print('REPRO check', res['in_domain'][0], ref, flush=True); assert abs(res['in_domain'][0] - ref) < 1e-6; continue
            rows.append(dict(dataset=ds, seed=seed, model=mode, eval='in_domain', auc=res['in_domain'][0], bal_acc=res['in_domain'][1], acc=res['in_domain'][2], n_params=npar))
        pd.DataFrame(rows).to_csv(OUT, mode='a', header=not os.path.exists(OUT), index=False); print('seed', seed, ds, flush=True)
