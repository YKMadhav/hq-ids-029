#!/usr/bin/env python3
"""UC-029 study (see PROTOCOL.md).  python3 -m uc029.run SEED [SEED ...]  -> uc029/results/raw_seed<SEED>.csv"""
import os, sys, time, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel, laplacian_kernel
from qadv.item1_geometric import zz_states, fidelity_kernel
from qadv.item4_zeroday import MPSBorn, bin_features, _pk
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'benchmark'))
import bcommon3
torch.set_num_threads(1)
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_FIT, N_BEN, CAP, MIN_FAM = 3000, 20000, 1500, 40


def load_unsw():
    raw = f'{REPO}/data_external/classical_raw'
    rd = lambda f: pd.read_csv(f'{raw}/{f}', encoding='utf-8-sig')
    tr = pd.concat([rd('UNSW_NB15_training-set_part1.csv'), rd('UNSW_NB15_training-set_part2.csv')], ignore_index=True)
    te = rd('UNSW_NB15_testing-set.csv')
    cols = [c for c in tr.columns if c != 'id']                     # 42 features + attack_cat + label
    key = [c for c in cols if c not in ('attack_cat', 'label')]
    tr, te = tr.drop_duplicates(key), te.drop_duplicates(key)
    h = lambda d: pd.util.hash_pandas_object(d[key], index=False)
    te = te[~h(te).isin(set(h(tr)))]
    num = [c for c in key if c not in ('proto', 'service', 'state')]
    f = lambda d: (np.log1p(d[num].clip(lower=0).to_numpy(float)), np.where(d.label == 0, 'Benign', d.attack_cat.astype(str).str.strip()))
    return f(tr), f(te)


def load_nf3():
    out = {}
    for s, d in bcommon3.load().items():
        cols = bcommon3.feats(d)
        d = d.drop_duplicates(cols).reset_index(drop=True)
        out[s] = (bcommon3.X_of(d, cols), d.fam.to_numpy().astype(str))
    return out


def split(data, seed):
    """-> dict of matrices: fit, cal (benign), test benign, dev/test attacks per family."""
    rng = np.random.RandomState(seed)
    take = lambda ix, n: rng.permutation(ix)[:n]
    if isinstance(data[0], tuple):                                  # separate train and test partitions
        (Xa, fa), (Xb, fb) = data
        b = rng.permutation(np.where(fa == 'Benign')[0])
        fit, cal = b[:N_FIT], b[N_FIT:N_FIT + N_BEN]
        S = {'fit': Xa[fit], 'cal': Xa[cal], 'ben': Xb[take(np.where(fb == 'Benign')[0], N_BEN)]}
        fams = sorted(f for f in set(fa) if f != 'Benign' and (fa == f).sum() >= MIN_FAM and (fb == f).sum() >= MIN_FAM / 2)
        dev = {f: Xa[take(np.where(fa == f)[0], CAP)] for f in fams}
        tst = {f: Xb[take(np.where(fb == f)[0], CAP)] for f in fams}
    else:
        X, fam = data
        b = rng.permutation(np.where(fam == 'Benign')[0])
        nf = min(N_FIT, int(.3 * len(b))); m = min(N_BEN, (len(b) - nf) // 2)
        S = {'fit': X[b[:nf]], 'cal': X[b[nf:nf + m]], 'ben': X[b[nf + m:nf + 2 * m]]}
        fams = sorted(f for f in set(fam) if f != 'Benign' and (fam == f).sum() >= MIN_FAM)
        dev, tst = {}, {}
        for f in fams:
            i = rng.permutation(np.where(fam == f)[0]); h = len(i) // 2
            dev[f], tst[f] = X[i[:h][:CAP]], X[i[h:][:CAP]]
    return S, dev, tst, fams


def kernel_ocsvm(kfun, Ftr, nu):
    m = OneClassSVM(kernel='precomputed', nu=nu).fit(kfun(Ftr, Ftr))
    sv, a, c = Ftr[m.support_], m.dual_coef_[0], m.intercept_[0]
    return lambda F: -np.concatenate([kfun(F[i:i + 4000], sv) @ a + c for i in range(0, len(F), 4000)])


def detectors(Xfit, Xfit8, seed):
    """yield (name, space, setting, fit()) ; fit() returns a score function (higher = more anomalous)."""
    for bw in (.25, .5, 1.0):
        for nu in (.01, .1):
            def q(bw=bw, nu=nu):
                g = kernel_ocsvm(fidelity_kernel, zz_states(Xfit8, 2, bw), nu)
                return lambda Z: np.concatenate([g(zz_states(Z[i:i + 4000], 2, bw)) for i in range(0, len(Z), 4000)])
            yield 'Quantum kernel', '8', f'bw={bw},nu={nu}', q
    for bw in (.5, 1.0, 2.0):
        for nu in (.01, .1):
            yield 'No-entanglement kernel', '8', f'bw={bw},nu={nu}', lambda bw=bw, nu=nu: kernel_ocsvm(lambda A, B: _pk(A, B, bw), Xfit8, nu)
    for g in (.3, 1.0, 3.0):
        for nu in (.01, .1):
            yield 'OCSVM RBF', '8', f'g={g},nu={nu}', lambda g=g, nu=nu: kernel_ocsvm(lambda A, B: rbf_kernel(A, B, gamma=g), Xfit8, nu)
            yield 'OCSVM Laplacian', '8', f'g={g},nu={nu}', lambda g=g, nu=nu: kernel_ocsvm(lambda A, B: laplacian_kernel(A, B, gamma=g), Xfit8, nu)
    for k in (1, 3, 5, 10, 20, 50):
        for space, X, name in (('8', Xfit8, 'kNN (8 inputs)'), ('all', Xfit, 'kNN (all inputs)')):
            def knn(k=k, X=X):
                m = NearestNeighbors(n_neighbors=k).fit(X)
                return lambda Z: m.kneighbors(Z)[0].mean(1)
            yield name, space, f'k={k}', knn
    for chi in (4, 8, 12):
        for bins in (4, 8):
            def mps(chi=chi, bins=bins):
                torch.manual_seed(seed)
                m = MPSBorn(8, bins, chi, seed); o = torch.optim.Adam(m.parameters(), .02)
                S = torch.tensor(bin_features(Xfit8, Xfit8, bins))
                for _ in range(200):
                    o.zero_grad(); m.nll(S).backward(); o.step()
                return lambda Z: m.score(torch.tensor(bin_features(Xfit8, Z, bins)))
            yield 'MPS Born machine', '8', f'chi={chi},bins={bins}', mps
    for n in (100, 300):
        for ms in (256, 1024, 3000):
            def iso(n=n, ms=ms):
                m = IsolationForest(n_estimators=n, max_samples=min(ms, len(Xfit)), random_state=seed).fit(Xfit)
                return lambda Z: -m.score_samples(Z)
            yield 'Isolation forest', 'all', f'n={n},m={ms}', iso
    for h in (4, 8, 16):
        for lr in (1e-3, 3e-3):
            def ae(h=h, lr=lr):
                torch.manual_seed(seed); d = Xfit.shape[1]
                net = nn.Sequential(nn.Linear(d, 24), nn.ReLU(), nn.Linear(24, h), nn.Tanh(), nn.Linear(h, 24), nn.ReLU(), nn.Linear(24, d))
                o = torch.optim.Adam(net.parameters(), lr); T = torch.tensor(Xfit, dtype=torch.float32)
                for _ in range(100):
                    p = torch.randperm(len(T))
                    for b in range(0, len(T), 128):
                        x = T[p[b:b + 128]]; o.zero_grad(); ((net(x) - x) ** 2).mean().backward(); o.step()
                def s(Z):
                    with torch.no_grad():
                        E = torch.tensor(Z, dtype=torch.float32); return ((net(E) - E) ** 2).mean(1).numpy()
                return s
            yield 'Autoencoder', 'all', f'h={h},lr={lr}', ae
    for eps in (1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        def maha(eps=eps):
            mu = Xfit.mean(0); P = np.linalg.inv(np.cov(Xfit.T) + eps * np.eye(Xfit.shape[1]))
            return lambda Z: np.einsum('ij,jk,ik->i', Z - mu, P, Z - mu)
        yield 'Mahalanobis', 'all', f'eps={eps}', maha


def run(name, data, seed):
    S, dev, tst, fams = split(data, seed)
    sc = MinMaxScaler().fit(S['fit']); scale = lambda X: np.clip(sc.transform(X), -1, 2)
    pca = PCA(8, random_state=seed).fit(scale(S['fit']))
    s8 = MinMaxScaler((0, np.pi)).fit(pca.transform(scale(S['fit'])))
    f8 = lambda X: np.clip(s8.transform(pca.transform(scale(X))), 0, np.pi)
    parts = [('cal', None, S['cal']), ('ben', None, S['ben'])] + [('dev', f, dev[f]) for f in fams] + [('tst', f, tst[f]) for f in fams]
    Z = {'all': [scale(p[2]) for p in parts], '8': [f8(p[2]) for p in parts]}
    ends = np.cumsum([len(p[2]) for p in parts])[:-1]
    rows = []
    for det, space, setting, fit in detectors(scale(S['fit']), f8(S['fit']), seed):
        t0 = time.time(); score = fit(); t_fit = time.time() - t0
        M = np.concatenate(Z[space])
        t0 = time.time(); s = np.nan_to_num(score(M), nan=0.0, posinf=1e18, neginf=-1e18); t_score = time.time() - t0
        s = np.split(s, ends); cal, ben = s[0], s[1]
        for alpha in (.01, .001):
            thr = np.quantile(cal, 1 - alpha, method='higher'); fpr = float((ben > thr).mean())
            for (kind, f, _), v in zip(parts[2:], s[2:]):
                rows.append(dict(dataset=name, seed=seed, detector=det, setting=setting, alpha=alpha, kind=kind, family=f,
                                 recall=float((v > thr).mean()), fpr=fpr, auc=roc_auc_score(np.r_[np.zeros(len(ben)), np.ones(len(v))], np.r_[ben, v]),
                                 n=len(v), n_fit=len(S['fit']), n_cal=len(cal), n_ben=len(ben), fit_s=t_fit, flows_per_s=len(M) / max(t_score, 1e-9)))
    return rows


if __name__ == '__main__':
    data = {'UNSW_official': load_unsw(), **load_nf3()}
    for seed in map(int, sys.argv[1:]):
        rows = []
        for n, d in data.items():
            t = time.time(); rows += run(n, d, seed); print(seed, n, f'{time.time() - t:.0f}s', flush=True)
            pd.DataFrame(rows).to_csv(f'{REPO}/uc029/results/raw_seed{seed}.csv', index=False)
