"""Supervised temporal split on CIC-IDS2017 (private sample, NOT committed).
Rolling-origin: for test day d in {Wed, Thu, Fri}, train on benign+attack flows from ALL EARLIER days only
(Mon..d-1), test on day d. Attack families in the test day are mostly unseen in training, so this mixes
drift and novelty. Models: logistic regression, random forest, RBF-SVM and ZZ quantum-kernel SVM, both with
hyperparameters chosen by 3-fold CV on TRAIN days only (RBF grid extended one step past the edge; quantum
grid of equal size). Metrics: AUC, FPR@95%TPR on the test day. Pre-registered success: quantum-kernel SVM
AUC above BOTH tuned RBF-SVM and RF on >= 2 of 3 days with paired-seed 95% CI excluding 0 (10 seeds)."""
import sys, numpy as np, pandas as pd
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import roc_auc_score
from qadv.common import seed_everything, fpr_at_tpr
from qadv.item1_geometric import zz_states, fidelity_kernel
ORDER = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']; NB, NA = 1500, 750
GAM = [0.01, 0.03, 0.1, 0.3, 1, 3, 10]; CS = [1, 10, 100]; BW = [0.1, 0.25, 0.5, 1.0, 2.0]

def main(path, seeds, out):
    d = pd.read_csv(path, low_memory=False)
    feats = [c for c in d.columns if c not in ('day', 'Timestamp', 'Label', 'src_file')]
    d[feats] = d[feats].replace([np.inf, -np.inf], np.nan).fillna(0)
    d['y'] = (d['Label'].astype(str).str.strip().str.upper() != 'BENIGN').astype(int); rows = []
    for seed in seeds:
        seed_everything(seed)
        samp = {}
        for day in ORDER:
            g = d[d.day == day]; b, a = g[g.y == 0], g[g.y == 1]
            samp[day] = pd.concat([b.sample(min(len(b), NB), random_state=seed), a.sample(min(len(a), NA), random_state=seed)]) if len(a) else b.sample(min(len(b), NB), random_state=seed)
        for k, test_day in enumerate(ORDER):
            if k < 2: continue
            tr = pd.concat([samp[x] for x in ORDER[:k]]); te = samp[test_day]
            if te.y.nunique() < 2 or tr.y.nunique() < 2: continue
            Xtr = np.log1p(tr[feats].clip(lower=0).to_numpy(float)); Xte = np.log1p(te[feats].clip(lower=0).to_numpy(float)); ytr, yte = tr.y.to_numpy(), te.y.to_numpy()
            sc = MinMaxScaler().fit(Xtr); pca = PCA(8, random_state=seed).fit(sc.transform(Xtr)); s2 = MinMaxScaler((0, np.pi)).fit(pca.transform(sc.transform(Xtr)))
            f8 = lambda a: np.clip(s2.transform(pca.transform(np.clip(sc.transform(a), -1, 2))), 0, np.pi)
            Ztr, Zte = f8(Xtr), f8(Xte); cv = StratifiedKFold(3, shuffle=True, random_state=0); res = {}
            res['LogReg'] = LogisticRegression(C=1, max_iter=3000, class_weight='balanced').fit(Ztr, ytr).decision_function(Zte)
            res['RandomForest'] = RandomForestClassifier(200, random_state=seed, n_jobs=1, class_weight='balanced').fit(Ztr, ytr).predict_proba(Zte)[:, 1]
            gs = GridSearchCV(SVC(class_weight='balanced'), {'gamma': GAM, 'C': CS}, scoring='roc_auc', cv=cv).fit(Ztr, ytr)
            if gs.best_params_['gamma'] in (GAM[0], GAM[-1]):
                gs = GridSearchCV(SVC(class_weight='balanced'), {'gamma': sorted(set(GAM + [GAM[0] / 3, GAM[-1] * 3])), 'C': CS}, scoring='roc_auc', cv=cv).fit(Ztr, ytr)
            res['RBF-SVM(CV)'] = gs.best_estimator_.decision_function(Zte)
            best = None
            for bw in BW:
                Q = zz_states(Ztr, 2, bw); K = fidelity_kernel(Q)
                for C in CS:
                    sc_ = [roc_auc_score(ytr[b], SVC(kernel='precomputed', C=C, class_weight='balanced').fit(K[np.ix_(a, a)], ytr[a]).decision_function(K[np.ix_(b, a)])) for a, b in cv.split(Ztr, ytr)]
                    if best is None or np.mean(sc_) > best[0]: best = (np.mean(sc_), bw, C)
            _, bw, C = best; Q = zz_states(Ztr, 2, bw)
            res['QKernel-SVM(CV)'] = SVC(kernel='precomputed', C=C, class_weight='balanced').fit(fidelity_kernel(Q), ytr).decision_function(fidelity_kernel(zz_states(Zte, 2, bw), Q))
            for m, s in res.items():
                rows.append(dict(seed=seed, test_day=test_day, model=m, auc=roc_auc_score(yte, s), fpr95=fpr_at_tpr(yte, s), n_train=len(tr), n_test=len(te))); print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)

if __name__ == '__main__':
    main(sys.argv[1], [int(x) for x in sys.argv[2].split(',')], sys.argv[3])
