"""Quantum fidelity kernel (real-amplitude data re-uploading feature map) vs RBF-SVM vs random-Fourier-features control, equal 6-config tuning budget.
Inputs: top-d PCA components (d = n_qubits in {4,8}) fit on train. n_train=3000, n_val=2000, n_test=5000. 10 seeds x 4 datasets. Also geometric difference g(K_rbf || K_q) (Huang et al. 2021)."""
import sys, os, time, numpy as np, pandas as pd, torch
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import qcommon as Q
H = Q.H; OUT = 'results/kernel.csv'; D, LOG = Q.load(); done = set()
if os.path.exists(OUT): d0 = pd.read_csv(OUT); done = set(zip(d0.dataset, d0.seed, d0.dim))
def qstate(Z, a, reps=2):
    with torch.no_grad(): return H.feature_state(torch.tensor(a * Z, dtype=torch.float32), reps).numpy().astype(np.float64)
def geo_diff(Kc, Kq, lam=1e-3):
    n = len(Kc); Kc = Kc / np.trace(Kc) * n; Kq = Kq / np.trace(Kq) * n; w, V = np.linalg.eigh(Kq); sq = (V * np.sqrt(np.maximum(w, 0))) @ V.T
    M = sq @ np.linalg.solve(Kc + lam * np.eye(n), sq); return float(np.sqrt(np.linalg.norm(M, 2)))
for seed in range(10):
    for ds in D:
        for dim in (4, 8):
            if (ds, seed, dim) in done: continue
            X, y = LOG[ds], D[ds][1]; t0 = time.time(); rs = np.random.RandomState(seed)
            tr, rest = train_test_split(np.arange(len(y)), train_size=3000, stratify=y, random_state=seed); va, rest = train_test_split(rest, train_size=2000, stratify=y[rest], random_state=seed); ts = rs.choice(rest, min(5000, len(rest)), replace=False)
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9; pca = PCA(dim, random_state=seed).fit((X[tr] - mu) / sd); f = lambda A: pca.transform((A - mu) / sd); Ztr, Zva, Zts = f(X[tr]), f(X[va]), f(X[ts]); s = Ztr.std(0); Ztr, Zva, Zts = Ztr / s, Zva / s, Zts / s
            res = {}
            def score(clf, Ktr, Kva, Kts, name, cfg):
                clf.fit(Ktr, y[tr]); pv = clf.decision_function(Kva); res.setdefault(name, []).append((roc_auc_score(y[va], pv), cfg, clf, Kts))
            for g in (.1, .3, 1.0):                          # RBF-SVM
                for C in (1, 10):
                    clf = SVC(kernel='rbf', gamma=g / dim, C=C); clf.fit(Ztr, y[tr]); res.setdefault('rbf_svm', []).append((roc_auc_score(y[va], clf.decision_function(Zva)), (g, C), clf, Zts))
            rff = {}
            for g in (.1, .3, 1.0):                          # RFF control: 2^dim random Fourier features of the RBF kernel + logistic regression
                W = rs.normal(0, np.sqrt(2 * g / dim), (dim, 2 ** dim)); b = rs.uniform(0, 2 * np.pi, 2 ** dim); phi = lambda Z, W=W, b=b: np.sqrt(2 / W.shape[1]) * np.cos(Z @ W + b)
                for C in (1, 10):
                    clf = LogisticRegression(C=C, max_iter=2000).fit(phi(Ztr), y[tr]); res.setdefault('rff_control', []).append((roc_auc_score(y[va], clf.decision_function(phi(Zva))), (g, C), clf, phi(Zts)))
            Kq_best = None
            for a in (.25, .5, 1.0):                         # quantum fidelity kernel
                Str, Sva, Sts = qstate(Ztr, a), qstate(Zva, a), qstate(Zts, a); Ktr, Kva, Kts = (Str @ Str.T) ** 2, (Sva @ Str.T) ** 2, (Sts @ Str.T) ** 2
                for C in (1, 10):
                    clf = SVC(kernel='precomputed', C=C); clf.fit(Ktr, y[tr]); res.setdefault('quantum_kernel_svm', []).append((roc_auc_score(y[va], clf.decision_function(Kva)), (a, C), clf, Kts, Ktr))
            rows = []
            for name, cand in res.items():
                best = max(cand, key=lambda t: t[0]); clf, Xt = best[2], best[3]; p = clf.decision_function(Xt); rows.append(dict(dataset=ds, seed=seed, dim=dim, model=name, val_auc=best[0], auc=roc_auc_score(y[ts], p), bal_acc=balanced_accuracy_score(y[ts], p > 0), cfg=str(best[1])))
            if seed < 3:
                n = 800; qb = max(res['quantum_kernel_svm'], key=lambda t: t[0]); a = qb[1][0]; Sg = qstate(Ztr[:n], a); Kq = (Sg @ Sg.T) ** 2; gb = max(res['rbf_svm'], key=lambda t: t[0])[1][0] / dim
                d2 = ((Ztr[:n, None, :] - Ztr[None, :n, :]) ** 2).sum(-1); Kc = np.exp(-gb * d2); rows[0]['geo_diff'] = geo_diff(Kc, Kq); rows[0]['n_geo'] = n
            pd.DataFrame(rows).to_csv(OUT, mode='a', header=not os.path.exists(OUT), index=False); print(ds, seed, dim, f'{time.time() - t0:.0f}s', flush=True)
