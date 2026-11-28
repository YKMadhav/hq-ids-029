"""Pre-registered test of the one unconfirmed lead: does the quantum kernel give a lower benign false-alarm rate under drift
at a threshold fixed on held-out Monday benign, at equal-or-better attack detection, against an EXTENDED classical grid?
Per config and Monday-threshold quantile q in {.90,.95,.99}: benign alarm rate and attack TPR per day (Tue-Fri), 10 seeds.
Quantum 'helps' only if some quantum config has lower alarm rate than every classical config whose TPR is within 0.02 of it
(equal-or-better detection), on >=2 of Wed/Thu/Fri, with a paired-by-seed bootstrap CI excluding 0. Same data/protocol as item5_cic2017_days.py."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
from qadv.common import seed_everything
from qadv.item1_geometric import zz_states, fidelity_kernel
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import OneClassSVM
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import laplacian_kernel
ORDER = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']; N_BEN, N_ATK, N_TRAIN = 3000, 1500, 2000; QS = (.90, .95, .99)

def main(path, seeds=10):
    d = pd.read_csv(path, low_memory=False); feats = [c for c in d.columns if c not in ('day', 'Timestamp', 'Label', 'src_file')]
    d[feats] = d[feats].replace([np.inf, -np.inf], np.nan).fillna(0); d['y'] = (d['Label'].astype(str).str.strip().str.upper() != 'BENIGN').astype(int); rows = []
    for seed in range(seeds):
        seed_everything(seed); rng = np.random.RandomState(seed); parts = []
        for day in ORDER:
            g = d[d.day == day]; b = g[g.y == 0]; a = g[g.y == 1]
            parts.append(pd.concat([b.sample(min(len(b), N_TRAIN + N_BEN if day == 'Monday' else N_BEN), random_state=seed), a.sample(min(len(a), N_ATK), random_state=seed)]))
        s = pd.concat(parts, ignore_index=True); X = np.log1p(s[feats].clip(lower=0).to_numpy(float)); y = s.y.to_numpy(); day = s.day.to_numpy()
        mon = rng.permutation(np.where((day == 'Monday') & (y == 0))[0]); tr, hold = mon[:N_TRAIN], mon[N_TRAIN:]
        sc = MinMaxScaler().fit(X[tr]); Xtr = sc.transform(X[tr]); pca = PCA(8, random_state=seed).fit(Xtr)
        s2 = MinMaxScaler((0, np.pi)).fit(pca.transform(Xtr)); f8 = lambda a: np.clip(s2.transform(pca.transform(np.clip(sc.transform(a), -1, 2))), 0, np.pi); Ztr = f8(X[tr])
        Zd = {dy: f8(X[np.where(day == dy)[0]]) for dy in ORDER[1:]}; Xd = {dy: X[np.where(day == dy)[0]] for dy in ORDER[1:]}; yd = {dy: y[np.where(day == dy)[0]] for dy in ORDER[1:]}
        Zh, Xh = f8(X[hold]), X[hold]; cfgs = {}
        for bw in (.5, 1., 2.):
            Qtr = zz_states(Ztr, 2, bw); oq = OneClassSVM(kernel='precomputed', nu=0.05).fit(fidelity_kernel(Qtr))
            cfgs[('Quantum', f'bw={bw}')] = (lambda Z, X_, Qtr=Qtr, oq=oq, bw=bw: -oq.decision_function(fidelity_kernel(zz_states(Z, 2, bw), Qtr)))
        for g_ in (.1, .3, 1, 3, 10, 30):
            m = OneClassSVM(gamma=g_, nu=0.05).fit(Ztr); cfgs[('RBF', f'gamma={g_}')] = (lambda Z, X_, m=m: -m.decision_function(Z))
        for g_ in (.1, .3, 1, 3, 10):
            m = OneClassSVM(kernel='precomputed', nu=0.05).fit(laplacian_kernel(Ztr, gamma=g_)); cfgs[('Laplacian', f'gamma={g_}')] = (lambda Z, X_, m=m, g_=g_: -m.decision_function(laplacian_kernel(Z, Ztr, gamma=g_)))
        for k in (5, 10, 30, 50):
            kn = NearestNeighbors(n_neighbors=k).fit(Ztr); cfgs[('kNN', f'k={k}')] = (lambda Z, X_, kn=kn: kn.kneighbors(Z)[0].mean(1))
        iso = IsolationForest(n_estimators=200, random_state=seed).fit(Xtr); cfgs[('IsolationForest', '39d')] = (lambda Z, X_: -iso.score_samples(sc.transform(X_)))
        mu = Ztr.mean(0); P = np.linalg.pinv(np.cov(Ztr.T)); cfgs[('Mahalanobis', '8d')] = (lambda Z, X_: np.einsum('ij,jk,ik->i', Z - mu, P, Z - mu))
        for (fam, cfg), fn in cfgs.items():
            sh = fn(Zh, Xh)
            for dy in ORDER[1:]:
                sc_ = fn(Zd[dy], Xd[dy]); yy = yd[dy]
                for q in QS:
                    thr = np.quantile(sh, q); rows.append({'seed': seed, 'family': fam, 'config': cfg, 'day': dy, 'q': q, 'alarm': float((sc_[yy == 0] > thr).mean()), 'tpr': float((sc_[yy == 1] > thr).mean())})
        print('seed', seed, flush=True); pd.DataFrame(rows).to_csv('results/qadv/item5_cic2017_alarm_test.csv', index=False)
if __name__ == '__main__': main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 10)
