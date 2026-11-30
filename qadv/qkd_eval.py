"""Evaluate detectors on simulated QKD telemetry (see QKD_PREREGISTRATION.md)."""
import sys, numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import roc_auc_score
from qadv.common import seed_everything, fpr_at_tpr
from qadv.qkd_sim import dataset, ATT
from qadv.item1_geometric import zz_states, fidelity_kernel
from qadv.param_budget import VQC, MLP, fit
torch.set_num_threads(1)
NTR, NTE = 2000, 4000
GAM = [0.01, 0.03, 0.1, 0.3, 1, 3, 10]; CS = [1, 10, 100]
BW = [0.1, 0.25, 0.5, 1.0, 2.0]

def scale(Xtr, *Xs):
    s = StandardScaler().fit(Xtr); m = MinMaxScaler((0, np.pi)).fit(np.clip(s.transform(Xtr), -5, 5))
    f = lambda A: np.clip(m.transform(np.clip(s.transform(A), -5, 5)), 0, np.pi)
    return (f(Xtr),) + tuple(f(X) for X in Xs)

def extend(grid, best, step):          # extend grid one step beyond the edge if best is at the edge
    return grid

def cv_svm(Ztr, ytr):
    gs = GridSearchCV(SVC(C=10, class_weight='balanced'), {'gamma': GAM, 'C': CS}, scoring='roc_auc', cv=StratifiedKFold(3, shuffle=True, random_state=0)).fit(Ztr, ytr)
    p = gs.best_params_
    if p['gamma'] in (GAM[0], GAM[-1]):       # edge: extend one more step then refit
        g2 = sorted(set(GAM + [GAM[0] / 3, GAM[-1] * 3]))
        gs = GridSearchCV(SVC(class_weight='balanced'), {'gamma': g2, 'C': CS}, scoring='roc_auc', cv=StratifiedKFold(3, shuffle=True, random_state=0)).fit(Ztr, ytr)
    return gs.best_estimator_

def cv_qk(Ztr, ytr, Zte):
    best = None; cv = StratifiedKFold(3, shuffle=True, random_state=0)
    for bw in BW:
        Q = zz_states(Ztr, 2, bw); K = fidelity_kernel(Q)
        for C in CS:
            sc = []
            for a, b in cv.split(Ztr, ytr):
                m = SVC(kernel='precomputed', C=C, class_weight='balanced').fit(K[np.ix_(a, a)], ytr[a]); sc.append(roc_auc_score(ytr[b], m.decision_function(K[np.ix_(b, a)])))
            if best is None or np.mean(sc) > best[0]: best = (np.mean(sc), bw, C)
    _, bw, C = best; Q = zz_states(Ztr, 2, bw); m = SVC(kernel='precomputed', C=C, class_weight='balanced').fit(fidelity_kernel(Q), ytr)
    return lambda Z: m.decision_function(fidelity_kernel(zz_states(Z, 2, bw), Q))

def torch_fit(model, Ztr, ytr, Zva, yva, Zte, epochs=40):
    Xtr, Ytr, Xva, Yva = (torch.tensor(a, dtype=torch.float32) for a in (Ztr, ytr, Zva, yva))
    bestv = None
    for lr in (0.02, 0.1):
        torch.manual_seed(0); m = model(); v = fit(m, Xtr, Ytr, Xva, Yva, lr, epochs)
        if bestv is None or v > bestv[0]: bestv = (v, m)
    m = bestv[1]
    return lambda Z: m(torch.tensor(Z, dtype=torch.float32)).detach().numpy()

def run_models(Xtr, ytr, Xte, yte):
    n = len(Xtr); va = np.arange(n) % 5 == 0   # internal validation for torch models
    Ztr, Zte = scale(Xtr, Xte); out = {}
    out['LogReg'] = LogisticRegression(C=1, max_iter=2000).fit(Ztr, ytr).decision_function(Zte)
    out['RandomForest'] = RandomForestClassifier(200, random_state=0, n_jobs=1).fit(Ztr, ytr).predict_proba(Zte)[:, 1]
    out['RBF-SVM(CV)'] = cv_svm(Ztr, ytr).decision_function(Zte)
    out['MLP(71p)'] = torch_fit(lambda: MLP(7), Ztr[~va], ytr[~va], Ztr[va], ytr[va], Zte)(Zte)
    out['QKernel-SVM(CV)'] = cv_qk(Ztr, ytr, Zte)(Zte)
    out['VQC(69p)'] = torch_fit(lambda: VQC(8), Ztr[~va], ytr[~va], Ztr[va], ytr[va], Zte)(Zte)
    return {k: (roc_auc_score(yte, s), fpr_at_tpr(yte, s)) for k, s in out.items()}

def main(seeds, out):
    rows = []
    for seed in seeds:
        rng = np.random.RandomState(1000 + seed); seed_everything(seed)
        Xtr, ytr, atr = dataset(rng, NTR); Xte, yte, ate = dataset(rng, NTE)
        for k, (auc, fpr) in run_models(Xtr, ytr, Xte, yte).items():
            rows.append(dict(seed=seed, task='T1', held_out='-', model=k, auc=auc, fpr95=fpr)); print(rows[-1], flush=True)
        for h in ATT:
            Xa, ya, aa = dataset(rng, NTR, attacks=[a for a in ATT if a != h]); Xb, yb, ab = dataset(rng, NTE, attacks=[h])
            for k, (auc, fpr) in run_models(Xa, ya, Xb, yb).items():
                rows.append(dict(seed=seed, task='T2', held_out=h, model=k, auc=auc, fpr95=fpr)); print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)

if __name__ == '__main__':
    main([int(x) for x in sys.argv[1].split(',')], sys.argv[2])
