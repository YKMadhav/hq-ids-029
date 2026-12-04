"""Follow-up: is the Thursday quantum-kernel edge real? Extends BOTH grids past their edges (RBF/Laplacian gamma 0.1,0.3;
quantum bw 2,4) and reports per-attack-label AUC on Wednesday and Thursday (benign of that day vs one label)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
from qadv.common import seed_everything
from qadv.item1_geometric import zz_states, fidelity_kernel
from sklearn.svm import OneClassSVM
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import laplacian_kernel
ORDER = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']; N_BEN, N_ATK, N_TRAIN = 3000, 1500, 2000

def main(path, seeds=6):
    d = pd.read_csv(path, low_memory=False); feats = [c for c in d.columns if c not in ('day', 'Timestamp', 'Label', 'src_file')]
    d[feats] = d[feats].replace([np.inf, -np.inf], np.nan).fillna(0); d['Label'] = d.Label.astype(str).str.replace(r'\s+', ' ', regex=True).str.replace('�', '-').str.strip()
    d['y'] = (d.Label.str.upper() != 'BENIGN').astype(int); rows = []
    for seed in range(seeds):
        seed_everything(seed); rng = np.random.RandomState(seed); parts = []
        for day in ORDER:
            g = d[d.day == day]; b = g[g.y == 0]; a = g[g.y == 1]
            parts.append(pd.concat([b.sample(min(len(b), N_TRAIN + N_BEN if day == 'Monday' else N_BEN), random_state=seed), a.groupby('Label', group_keys=False).apply(lambda q: q.sample(min(len(q), 700), random_state=seed))]))
        s = pd.concat(parts, ignore_index=True); X = np.log1p(s[feats].clip(lower=0).to_numpy(float)); y = s.y.to_numpy(); day = s.day.to_numpy(); lab = s.Label.to_numpy()
        mon = rng.permutation(np.where((day == 'Monday') & (y == 0))[0]); tr = mon[:N_TRAIN]
        sc = MinMaxScaler().fit(X[tr]); Xtr = sc.transform(X[tr]); pca = PCA(8, random_state=seed).fit(Xtr)
        s2 = MinMaxScaler((0, np.pi)).fit(pca.transform(Xtr)); f8 = lambda a: np.clip(s2.transform(pca.transform(np.clip(sc.transform(a), -1, 2))), 0, np.pi); Ztr = f8(X[tr])
        cfgs = {}
        for bw in (1., 2., 4.):
            Qtr = zz_states(Ztr, 2, bw); oq = OneClassSVM(kernel='precomputed', nu=0.05).fit(fidelity_kernel(Qtr)); cfgs[('Quantum', f'bw={bw}')] = lambda Z, Qtr=Qtr, oq=oq, bw=bw: -oq.decision_function(fidelity_kernel(zz_states(Z, 2, bw), Qtr))
        for g_ in (0.1, 0.3, 1, 3):
            m = OneClassSVM(gamma=g_, nu=0.05).fit(Ztr); cfgs[('RBF', f'gamma={g_}')] = lambda Z, m=m: -m.decision_function(Z)
            m2 = OneClassSVM(kernel='precomputed', nu=0.05).fit(laplacian_kernel(Ztr, gamma=g_)); cfgs[('Laplacian', f'gamma={g_}')] = lambda Z, m2=m2, g_=g_: -m2.decision_function(laplacian_kernel(Z, Ztr, gamma=g_))
        for dy in ('Wednesday', 'Thursday'):
            idx = np.where(day == dy)[0]; Z = f8(X[idx]); yy = y[idx]; ll = lab[idx]
            for (fam, cfg), fn in cfgs.items():
                sc_ = fn(Z)
                for L in np.unique(ll[yy == 1]):
                    mk = (yy == 0) | (ll == L)
                    if (ll == L).sum() >= 15: rows.append({'seed': seed, 'day': dy, 'family': fam, 'config': cfg, 'label': L, 'n': int((ll == L).sum()), 'auc': roc_auc_score(yy[mk], sc_[mk])})
                rows.append({'seed': seed, 'day': dy, 'family': fam, 'config': cfg, 'label': 'ALL_ATTACKS', 'n': int(yy.sum()), 'auc': roc_auc_score(yy, sc_)})
        print('seed', seed, flush=True); pd.DataFrame(rows).to_csv('results/qadv/item5_cic2017_thursday.csv', index=False)
if __name__ == '__main__': main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6)
