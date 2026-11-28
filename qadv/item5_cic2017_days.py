"""Day-wise temporal drift on CIC-IDS2017 (Mon-Fri), benign-only detectors trained on MONDAY benign traffic.
Input: private sample made by make_cic2017_sample.py (columns day, Timestamp, Label, features). NOT committed (licence).
Day order is taken from the day column (file name); within-day Timestamps use a 12h clock without AM/PM in this release and
Tuesday-Friday dates are parsed day-first inconsistently, so they are deliberately NOT used.
Per day and detector: AUC and FPR@95%TPR (day's benign vs day's attacks) and the benign false-alarm rate at a threshold fixed on
held-out Monday benign (5% by construction on Monday = pure benign drift). Plus a domain-classifier AUC for benign shift."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
from qadv.common import seed_everything, fpr_at_tpr
from qadv.item1_geometric import zz_states, fidelity_kernel
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import OneClassSVM
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score

ORDER = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
N_BEN, N_ATK, N_TRAIN = 3000, 1500, 2000

def main(path, seeds=5):
    d = pd.read_csv(path, low_memory=False)
    feats = [c for c in d.columns if c not in ('day', 'Timestamp', 'Label', 'src_file')]
    d[feats] = d[feats].replace([np.inf, -np.inf], np.nan).fillna(0)
    d['y'] = (d['Label'].astype(str).str.strip().str.upper() != 'BENIGN').astype(int)
    rows = []
    for seed in range(seeds):
        seed_everything(seed); rng = np.random.RandomState(seed)
        parts = []
        for day in ORDER:
            g = d[d.day == day]; b = g[g.y == 0]; a = g[g.y == 1]
            nb = N_TRAIN + N_BEN if day == 'Monday' else N_BEN
            parts.append(pd.concat([b.sample(min(len(b), nb), random_state=seed), a.sample(min(len(a), N_ATK), random_state=seed)]))
        s = pd.concat(parts, ignore_index=True)
        X = np.log1p(s[feats].clip(lower=0).to_numpy(float)); y = s.y.to_numpy(); day = s.day.to_numpy()
        mon = np.where((day == 'Monday') & (y == 0))[0]; mon = rng.permutation(mon); tr, hold = mon[:N_TRAIN], mon[N_TRAIN:]
        sc = MinMaxScaler().fit(X[tr]); Xtr = sc.transform(X[tr]); pca = PCA(8, random_state=seed).fit(Xtr)
        s2 = MinMaxScaler((0, np.pi)).fit(pca.transform(Xtr)); f8 = lambda a: np.clip(s2.transform(pca.transform(np.clip(sc.transform(a), -1, 2))), 0, np.pi)
        Ztr = f8(X[tr]); Qtr = zz_states(Ztr, 2, 0.5)
        iso = IsolationForest(n_estimators=200, random_state=seed).fit(Xtr); knn = NearestNeighbors(n_neighbors=10).fit(Ztr)
        rbf = OneClassSVM(gamma=3.0, nu=0.05).fit(Ztr); oq = OneClassSVM(kernel='precomputed', nu=0.05).fit(fidelity_kernel(Qtr))
        dets = {'IsolationForest': lambda A, Z, Q: -iso.score_samples(sc.transform(A)),
                'kNN(8d PCA)': lambda A, Z, Q: knn.kneighbors(Z)[0].mean(1),
                'OCSVM-RBF(8d,gamma=3)': lambda A, Z, Q: -rbf.decision_function(Z),
                'OCSVM-QuantumKernel(8q,bw=0.5)': lambda A, Z, Q: -oq.decision_function(fidelity_kernel(Q, Qtr))}
        Zh = f8(X[hold]); Qh = zz_states(Zh, 2, 0.5)
        thr = {n: np.quantile(fn(X[hold], Zh, Qh), 0.95) for n, fn in dets.items()}
        for dy in ORDER:
            sel = np.where(day == dy)[0] if dy != 'Monday' else np.concatenate([hold, np.where((day == 'Monday') & (y == 1))[0]])
            yy = y[sel]; Z = f8(X[sel]); Q = zz_states(Z, 2, 0.5)
            for name, fn in dets.items():
                sc_ = fn(X[sel], Z, Q); ben = sc_[yy == 0]
                row = {'seed': seed, 'day': dy, 'detector': name, 'benign_alarm_rate': float((ben > thr[name]).mean()),
                       'auc': np.nan, 'fpr_at_95tpr': np.nan}
                if yy.min() != yy.max(): row['auc'] = roc_auc_score(yy, sc_); row['fpr_at_95tpr'] = fpr_at_tpr(yy, sc_)
                rows.append(row)
            if dy != 'Monday':
                bsel = sel[yy == 0]; m = min(len(bsel), len(Ztr)); Xd = np.vstack([Ztr[:m], f8(X[bsel[:m]])]); yd = np.r_[np.zeros(m), np.ones(m)]
                p = cross_val_predict(RandomForestClassifier(100, random_state=seed, n_jobs=1), Xd, yd, cv=3, method='predict_proba')[:, 1]
                rows.append({'seed': seed, 'day': dy, 'detector': 'benign_shift_domain_AUC', 'auc': roc_auc_score(yd, p)})
        print('seed', seed, 'done', flush=True)
    r = pd.DataFrame(rows); r.to_csv('results/qadv/item5_cic2017_days.csv', index=False)
    for m in ('auc', 'fpr_at_95tpr', 'benign_alarm_rate'):
        print(m); print(r.pivot_table(index='day', columns='detector', values=m).reindex(ORDER).round(3).to_string())

if __name__ == '__main__': main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5)
