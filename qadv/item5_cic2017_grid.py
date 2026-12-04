"""Fair-grid follow-up to item5_cic2017_days.py: the first pass used one fixed setting per detector, and an earlier UNSW
'quantum win' vanished once the classical grid was widened. Here every family gets a grid; selection is leave-day-out
(choose the config with best mean AUC on TUESDAY, report WEDNESDAY-FRIDAY) so no config is tuned on the days it is scored on.
Families (same 8-d PCA input for all kernels): quantum ZZ kernel bw in {.25,.5,1,2}; RBF gamma in {1,3,10,30,100};
Laplacian gamma in {1,3,10,30}; kNN k in {5,10,30}. nu=0.05 for all one-class SVMs."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
from qadv.common import seed_everything, fpr_at_tpr
from qadv.item1_geometric import zz_states, fidelity_kernel
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import OneClassSVM
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import laplacian_kernel
ORDER = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']; N_BEN, N_ATK, N_TRAIN = 3000, 1500, 2000

def main(path, seeds=6):
    d = pd.read_csv(path, low_memory=False)
    feats = [c for c in d.columns if c not in ('day', 'Timestamp', 'Label', 'src_file')]
    d[feats] = d[feats].replace([np.inf, -np.inf], np.nan).fillna(0)
    d['y'] = (d['Label'].astype(str).str.strip().str.upper() != 'BENIGN').astype(int); rows = []
    for seed in range(seeds):
        seed_everything(seed); rng = np.random.RandomState(seed); parts = []
        for day in ORDER:
            g = d[d.day == day]; b = g[g.y == 0]; a = g[g.y == 1]
            parts.append(pd.concat([b.sample(min(len(b), N_TRAIN + N_BEN if day == 'Monday' else N_BEN), random_state=seed), a.sample(min(len(a), N_ATK), random_state=seed)]))
        s = pd.concat(parts, ignore_index=True); X = np.log1p(s[feats].clip(lower=0).to_numpy(float)); y = s.y.to_numpy(); day = s.day.to_numpy()
        mon = rng.permutation(np.where((day == 'Monday') & (y == 0))[0]); tr, hold = mon[:N_TRAIN], mon[N_TRAIN:]
        sc = MinMaxScaler().fit(X[tr]); Xtr = sc.transform(X[tr]); pca = PCA(8, random_state=seed).fit(Xtr)
        s2 = MinMaxScaler((0, np.pi)).fit(pca.transform(Xtr)); f8 = lambda a: np.clip(s2.transform(pca.transform(np.clip(sc.transform(a), -1, 2))), 0, np.pi)
        Ztr = f8(X[tr]); sels = {dy: (np.where(day == dy)[0] if dy != 'Monday' else np.concatenate([hold, np.where((day == 'Monday') & (y == 1))[0]])) for dy in ORDER}
        Zd = {dy: f8(X[sels[dy]]) for dy in ORDER}; Zh = f8(X[hold])
        cfgs = {}
        for bw in (.25, .5, 1., 2.):
            Qtr = zz_states(Ztr, 2, bw); oq = OneClassSVM(kernel='precomputed', nu=0.05).fit(fidelity_kernel(Qtr))
            cfgs[('Quantum', f'bw={bw}')] = lambda Z, Qtr=Qtr, oq=oq, bw=bw: -oq.decision_function(fidelity_kernel(zz_states(Z, 2, bw), Qtr))
        for g_ in (1, 3, 10, 30, 100):
            m = OneClassSVM(gamma=g_, nu=0.05).fit(Ztr); cfgs[('RBF', f'gamma={g_}')] = lambda Z, m=m: -m.decision_function(Z)
        for g_ in (1, 3, 10, 30):
            m = OneClassSVM(kernel='precomputed', nu=0.05).fit(laplacian_kernel(Ztr, gamma=g_)); cfgs[('Laplacian', f'gamma={g_}')] = lambda Z, m=m, g_=g_: -m.decision_function(laplacian_kernel(Z, Ztr, gamma=g_))
        for k in (5, 10, 30):
            kn = NearestNeighbors(n_neighbors=k).fit(Ztr); cfgs[('kNN', f'k={k}')] = lambda Z, kn=kn: kn.kneighbors(Z)[0].mean(1)
        for (fam, cfg), fn in cfgs.items():
            thr = np.quantile(fn(Zh), .95)
            for dy in ORDER:
                yy = y[sels[dy]]; sc_ = fn(Zd[dy]); r = {'seed': seed, 'family': fam, 'config': cfg, 'day': dy, 'benign_alarm_rate': float((sc_[yy == 0] > thr).mean()), 'auc': np.nan, 'fpr_at_95tpr': np.nan}
                if yy.min() != yy.max(): r['auc'] = roc_auc_score(yy, sc_); r['fpr_at_95tpr'] = fpr_at_tpr(yy, sc_)
                rows.append(r)
        print('seed', seed, 'done', flush=True); pd.DataFrame(rows).to_csv('results/qadv/item5_cic2017_grid.csv', index=False)

if __name__ == '__main__': main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6)
