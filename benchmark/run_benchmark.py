"""Three-source benchmark on the v2 samples. Usage: python3 -I run_benchmark.py e1|e2|e3
 e1  can benign traffic alone identify the source dataset?  (domain-leak test)
 e2  label compatibility: does family F trained on source A transfer to family F in source B better than other families do?
 e3  leave-one-source-out baseline on the target's REALISTIC pool, with 0/100/1000 labelled target flows."""
import sys, os, numpy as np, pandas as pd, xgboost as xgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + '/../quantum')
import bcommon as B
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score
D = B.load(); COLS = B.feats(D['NF_UNSW']); X = {s: B.X_of(D[s], COLS) for s in B.SRC}
XG = lambda seed: xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=.1, subsample=.8, colsample_bytree=.8, n_jobs=1, random_state=seed, verbosity=0)
def auc(y, p): return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float('nan')
stage = sys.argv[1]
if stage == 'e1':
    rows = []
    def cv(Xa, ya, k=5, seed=0):
        oof = np.zeros((len(ya), len(np.unique(ya))))
        for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(Xa, ya):
            m = XG(seed); m.fit(Xa[tr], ya[tr]); oof[te] = m.predict_proba(Xa[te])
        return float((oof.argmax(1) == ya).mean()), float(roc_auc_score(ya, oof[:, 1] if oof.shape[1] == 2 else oof, **({} if oof.shape[1] == 2 else {'multi_class': 'ovr'})))
    for name, sel in [('benign', lambda d: d.fam == 'Benign'), ('DoS', lambda d: d.fam == 'DoS'), ('attack_all', lambda d: d.fam != 'Benign')]:
        parts = []; ys = []
        for i, s in enumerate(B.SRC):
            ix = np.flatnonzero(sel(D[s]).values); ix = np.random.RandomState(0).choice(ix, min(len(ix), 15000), replace=False); parts.append(X[s][ix]); ys.append(np.full(len(ix), i))
        Xa, ya = np.vstack(parts), np.concatenate(ys); acc, a = cv(Xa, ya); rows.append(dict(subset=name, dropped_top=0, n=len(ya), acc=acc, auc=a)); print(name, 'n', len(ya), 'acc', round(acc, 4), 'macroAUC', round(a, 4), flush=True)
        if name == 'benign':
            m = XG(0); m.fit(Xa, ya); imp = pd.Series(m.get_booster().get_score(importance_type='gain')); imp.index = [COLS[int(k[1:])] for k in imp.index]; imp = imp.sort_values(ascending=False); print('top features:', (imp / imp.sum()).round(3).head(6).to_dict())
            order = [COLS.index(c) for c in imp.index]
            for k in [1, 3, 5, 10, 20]:
                keep = [j for j in range(len(COLS)) if j not in order[:k]]; acc, a = cv(Xa[:, keep], ya, k=3); rows.append(dict(subset='benign', dropped_top=k, n=len(ya), acc=acc, auc=a)); print('  drop top', k, 'acc', round(acc, 4), 'AUC', round(a, 4), flush=True)
    pairs = []
    Xb = {s: X[s][(D[s].fam == 'Benign').values] for s in B.SRC}
    for i in range(3):
        for j in range(i + 1, 3):
            a, b = Xb[B.SRC[i]][:10000], Xb[B.SRC[j]][:10000]; Xa, ya = np.vstack([a, b]), np.r_[np.zeros(len(a)), np.ones(len(b))].astype(int); acc, au = cv(Xa, ya); pairs.append(dict(pair=f'{B.SRC[i]} vs {B.SRC[j]}', acc=acc, auc=au)); print('pair', B.SRC[i], B.SRC[j], round(acc, 4))
    pd.DataFrame(rows).to_csv('results/e1_source_id.csv', index=False); pd.DataFrame(pairs).to_csv('results/e1_pairs.csv', index=False)
if stage == 'e2':
    rows = []; XG = lambda seed: xgb.XGBClassifier(n_estimators=80, max_depth=5, learning_rate=.15, subsample=.8, colsample_bytree=.8, n_jobs=1, random_state=seed, verbosity=0)   # lighter: 16 ordered pairs x ~12 fits
    def sub(ix, n, rs): return rs.choice(ix, min(n, len(ix)), replace=False)
    for F in B.MULTI:
        have = [s for s in B.SRC if (D[s].fam == F).sum() >= 100]
        for A in have:
            for T in have:
                if A == T: continue
                for seed in range(2):
                    rs = np.random.RandomState(seed); dA, dT = D[A], D[T]
                    ben_A = sub(np.flatnonzero((dA.fam == 'Benign') & (dA.pool == 'balanced')), 8000, rs)
                    te_pos = np.flatnonzero((dT.fam == F).values); te_neg = sub(np.flatnonzero((dT.fam == 'Benign').values), 8000, rs); Xte = np.vstack([X[T][te_pos], X[T][te_neg]]); yte = np.r_[np.ones(len(te_pos)), np.zeros(len(te_neg))].astype(int)
                    def fit_eval(fams):
                        pos = np.concatenate([sub(np.flatnonzero((dA.fam == g).values), 6000, rs) for g in fams]); Xtr = np.vstack([X[A][pos], X[A][ben_A]]); ytr = np.r_[np.ones(len(pos)), np.zeros(len(ben_A))].astype(int)
                        m = XG(seed); m.fit(Xtr, ytr); return auc(yte, m.predict_proba(Xte)[:, 1])
                    same = fit_eval([F]); others = [g for g in dA.fam.unique() if g not in ('Benign', F) and (dA.fam == g).sum() >= 100]
                    ctrl = [fit_eval([g]) for g in others]; allatk = fit_eval([g for g in dA.fam.unique() if g != 'Benign'])
                    # in-source reference: A->A held-out split
                    ia = np.flatnonzero((dA.fam == F).values); ib = np.flatnonzero((dA.fam == 'Benign').values); ib = sub(ib, 8000, rs); tr_a, te_a = train_test_split(ia, test_size=.3, random_state=seed); tr_b, te_b = train_test_split(ib, test_size=.3, random_state=seed)
                    m = XG(seed); m.fit(np.vstack([X[A][tr_a], X[A][tr_b]]), np.r_[np.ones(len(tr_a)), np.zeros(len(tr_b))].astype(int)); ref = auc(np.r_[np.ones(len(te_a)), np.zeros(len(te_b))].astype(int), m.predict_proba(np.vstack([X[A][te_a], X[A][te_b]]))[:, 1])
                    rows.append(dict(family=F, train=A, test=T, seed=seed, n_test_pos=len(te_pos), same_family=same, other_family_mean=float(np.nanmean(ctrl)), other_family_max=float(np.nanmax(ctrl)), other_family_n=len(ctrl), all_attacks=allatk, in_source=ref))
        print(F, 'done', flush=True)
    pd.DataFrame(rows).to_csv('results/e2_compat.csv', index=False)
if stage == 'e3':
    import qcommon as Q, time as _time
    import torch; torch.set_num_threads(1)   # macOS: xgboost and torch ship separate OpenMP runtimes; a multi-threaded torch call after an xgboost fit deadlocked (0% CPU). One thread each avoids it; the model is tiny.
    XG = lambda seed: xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=.1, subsample=.8, colsample_bytree=.8, n_jobs=1, random_state=seed, verbosity=0)
    _T0 = _time.time()   # progress heartbeat only; no effect on results
    SHOT_W, NTR = 10.0, 12000; rows = []; fam_rows = []
    for T in B.SRC:
        tr_src = [s for s in B.SRC if s != T]; dT = D[T]; te_ix = np.flatnonzero((dT.pool == 'realistic').values); Xte, yte = X[T][te_ix], dT.Label.values[te_ix]; bal_T = np.flatnonzero((dT.pool == 'balanced').values)
        cal_src = np.vstack([X[s][((D[s].pool == 'realistic') & (D[s].fam == 'Benign')).values][:4000] for s in tr_src])
        for seed in range(3):
            rs = np.random.RandomState(seed); pool = np.vstack([X[s][(D[s].pool == 'balanced').values] for s in tr_src]); ypool = np.concatenate([D[s].Label.values[(D[s].pool == 'balanced').values] for s in tr_src])
            ii = rs.choice(len(ypool), min(NTR, len(ypool)), replace=False); Xb, yb = pool[ii], ypool[ii]; shots_order = rs.permutation(bal_T)
            for k in [0, 100, 1000]:
                sh = shots_order[:k]; sh_b = sh[dT.Label.values[sh] == 0]; cal_idx = sh_b[:len(sh_b) // 2]; tr_sh = np.setdiff1d(sh, cal_idx) if k else sh   # half of the benign shots are held out to set the threshold (never trained on)
                Xtr = np.vstack([Xb, X[T][tr_sh]]) if k else Xb; ytr = np.r_[yb, dT.Label.values[tr_sh]] if k else yb; w = np.r_[np.ones(len(yb)), np.full(len(tr_sh), SHOT_W)] if k else np.ones(len(yb))
                rest_fam = np.setdiff1d(bal_T, sh); ben_te = np.flatnonzero((dT.fam == 'Benign').values & (dT.pool == 'realistic').values)
                for model in ['xgb', 'full', 'classical']:
                    if model == 'xgb':
                        m = XG(seed); m.fit(Xtr, ytr, sample_weight=w); sc = lambda Z, m=m: m.predict_proba(Z)[:, 1]; s_te, s_cal = sc(Xte), sc(cal_src); fam_sc = {}
                        fam_all = sc(X[T][rest_fam]); s_ben_sh = sc(X[T][cal_idx]) if len(cal_idx) else np.array([])
                    else:
                        zero = lambda Z: (Z, np.zeros(len(Z), dtype=int))
                        ev = {'te': (Xte, yte), 'cal': zero(cal_src), 'fam': zero(X[T][rest_fam]), 'bsh': zero(X[T][cal_idx]) if len(cal_idx) else zero(np.zeros((1, Xte.shape[1])))}
                        o, npar = Q.train_eval(model, Xtr, ytr, seed, ev, w=w, epochs=8); s_te, s_cal, fam_all, s_ben_sh = o['te'][3], o['cal'][3], o['fam'][3], (o['bsh'][3] if k else np.array([]))
                    use_t = len(s_ben_sh) >= 15; thr = float(np.quantile(s_ben_sh if use_t else s_cal, .95)); pred = s_te > thr
                    rows.append(dict(target=T, seed=seed, k=k, model=model, auc=auc(yte, s_te), thr_from='target_benign_shots' if use_t else 'source_benign', fpr=float(pred[yte == 0].mean()), tpr=float(pred[yte == 1].mean()), n_cal=int(len(cal_idx)), prevalence=float(yte.mean())))
                    print(f'  [{_time.strftime("%H:%M:%S")}] +{(_time.time() - _T0) / 60:.1f} min  target={T} seed={seed} k={k} model={model} auc={rows[-1]["auc"]:.4f}', flush=True)
                    fa = dT.fam.values[rest_fam]; sb = s_te[yte == 0]
                    for g in np.unique(fa):
                        if g == 'Benign' or (fa == g).sum() < 20: continue
                        fam_rows.append(dict(target=T, seed=seed, k=k, model=model, family=g, n=int((fa == g).sum()), auc=auc(np.r_[np.ones((fa == g).sum()), np.zeros(len(sb))], np.r_[fam_all[fa == g], sb])))
            # in-domain reference (train on target's balanced pool only)
            ii = rs.choice(len(bal_T), min(NTR, len(bal_T)), replace=False); m = XG(seed); m.fit(X[T][bal_T[ii]], dT.Label.values[bal_T[ii]]); rows.append(dict(target=T, seed=seed, k=-1, model='xgb_in_domain', auc=auc(yte, m.predict_proba(Xte)[:, 1]), thr_from='n/a', fpr=np.nan, tpr=np.nan, prevalence=float(yte.mean())))
        print(T, 'done', flush=True); pd.DataFrame(rows).to_csv('results/e3_loso.csv', index=False); pd.DataFrame(fam_rows).to_csv('results/e3_family.csv', index=False)
