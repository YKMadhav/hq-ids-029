"""Qubit-count / depth sweep: full vs frozen vs parameter-matched classical, 10 seeds, UNSW_orig and NF_TON."""
import sys, os, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import qcommon as Q
OUT = 'results/sweep.csv'; D, LOG = Q.load(); done = set()
if os.path.exists(OUT): d0 = pd.read_csv(OUT); done = set(zip(d0.dataset, d0.seed, d0.nq, d0.reps))
for seed in range(10):
    for ds in ('UNSW_orig', 'NF_TON'):
        for nq, reps in [(4, 4), (6, 2), (8, 2), (8, 4)]:
            if (ds, seed, nq, reps) in done: continue
            X, y = LOG[ds], D[ds][1]; tr, va, ts = Q.split(y, seed); mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9; zz = lambda A: (A - mu) / sd; rows = []; t0 = time.time()
            for mode in ('full', 'frozen', 'classical'):
                res, npar = Q.train_eval(mode, zz(X[tr]), y[tr], seed, {'in_domain': (zz(X[ts]), y[ts])}, nq=nq, reps=reps)
                rows.append(dict(dataset=ds, seed=seed, nq=nq, reps=reps, model=mode, auc=res['in_domain'][0], bal_acc=res['in_domain'][1], n_params=npar))
            pd.DataFrame(rows).to_csv(OUT, mode='a', header=not os.path.exists(OUT), index=False); print(ds, seed, nq, reps, f'{time.time() - t0:.0f}s', flush=True)
