"""NetFlow directions: (1) active labelling, (2) label-free drift monitoring, (3) evasion robustness, (4) feature stability.
Usage: python3 -I netflow_directions.py DIR_WITH_3_SAMPLES OUT_DIR [stage: active|drift|evasion|features|all]"""
import sys, glob, json, os, numpy as np, pandas as pd
from scipy.stats import ks_2samp, spearmanr
from sklearn.model_selection import train_test_split
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from xgboost import XGBClassifier
D, OUT = sys.argv[1:3]; STAGE = sys.argv[3] if len(sys.argv) > 3 else 'all'; os.makedirs(OUT, exist_ok=True)
NAMES = {'UNSW': 'UNSW-NB15', 'TON': 'ToN-IoT', 'CIC18': 'CSE-CIC-IDS2018'}; DS = {}
for k, key in NAMES.items():
    f = sorted(p for p in glob.glob(f'{D}/*') if key in os.path.basename(p) and p.endswith('-v2_sample.csv'))[0]; DS[k] = pd.read_csv(f).drop(columns='sample_weight').drop_duplicates().reset_index(drop=True)
FEAT = [c for c in DS['TON'].columns if c not in ('Label', 'Attack')]
L = {k: np.log1p(np.abs(d[FEAT].values.astype(float))) for k, d in DS.items()}; Y = {k: d.Label.values for k, d in DS.items()}
Z = lambda X: (X - X.mean(0)) / (X.std(0) + 1e-9)
XGB = lambda s=0: XGBClassifier(n_estimators=150, max_depth=6, learning_rate=.1, subsample=.8, n_jobs=2, random_state=s, eval_metric='logloss')
def cap(X, y, n, s): i = np.random.RandomState(s).choice(len(y), min(n, len(y)), replace=False); return X[i], y[i]
PAIRS = [(a, b) for a in DS for b in DS if a != b]; res = {}

if STAGE in ('active', 'all'):
    rows = []
    for s in range(3):
        for a, b in PAIRS:
            Xa, Xb = Z(L[a]), Z(L[b]); ya, yb = Y[a], Y[b]; Xa_, ya_ = cap(Xa, ya, 40000, s)
            pool, test = train_test_split(np.arange(len(yb)), test_size=.5, stratify=yb, random_state=s)
            p0 = XGB(s).fit(Xa_, ya_).predict_proba(Xb[pool])[:, 1]; rng = np.random.RandomState(s)
            def kmeans_pick(idx, k): km = MiniBatchKMeans(k, random_state=s, n_init=3).fit(Xb[pool][idx]); d = ((Xb[pool][idx][:, None, :] - km.cluster_centers_[None]) ** 2).sum(2) if len(idx) * k < 2e6 else None; return np.unique(idx[np.argmin(d, 0)]) if d is not None else idx[:k]
            for k in (50, 100, 300):
                unc = np.argsort(np.abs(p0 - .5))
                sel = {'random': rng.choice(len(pool), k, replace=False), 'uncertainty': unc[:k], 'diversity': kmeans_pick(np.arange(len(pool)), k), 'uncertain_diverse': kmeans_pick(unc[:max(5 * k, int(.3 * len(pool)))], k),
                       'score_stratified': np.concatenate([np.where((p0 >= lo) & (p0 < hi))[0][:k // 4] for lo, hi in [(0, .05), (.05, .5), (.5, .95), (.95, 1.01)]])}
                for st, ix in sel.items():
                    t = pool[ix]; yt = yb[t]
                    if len(set(yt)) < 2: rows.append(dict(pair=f'{a}->{b}', seed=s, k=k, strategy=st, auc=np.nan, bal_acc=np.nan, attack_frac=float(yt.mean()), n=len(t))); continue
                    w = np.r_[np.ones(len(ya_)), np.full(len(t), len(ya_) / len(t) * .5)]; m = XGB(s).fit(np.r_[Xa_, Xb[t]], np.r_[ya_, yt], sample_weight=w); p = m.predict_proba(Xb[test])[:, 1]
                    rows.append(dict(pair=f'{a}->{b}', seed=s, k=k, strategy=st, auc=roc_auc_score(yb[test], p), bal_acc=balanced_accuracy_score(yb[test], p > .5), attack_frac=float(yt.mean()), n=len(t)))
        print('active seed', s, flush=True)
    R = pd.DataFrame(rows); R.to_csv(f'{OUT}/active_labelling.csv', index=False); print(R.groupby(['k', 'strategy'])[['auc', 'bal_acc', 'attack_frac']].mean().round(3).to_string()); print('single-class failures:', int(R.auc.isna().sum()), 'of', len(R))

if STAGE in ('drift', 'all'):
    rows = []
    for s in range(3):
        for a, b in PAIRS:
            Xa, Xb = Z(L[a]), L[b]; mu, sd = L[a].mean(0), L[a].std(0) + 1e-9; Xb = (L[b] - mu) / sd   # target scaled with SOURCE stats (deployment reality)
            tr, ho = train_test_split(np.arange(len(Y[a])), test_size=.2, stratify=Y[a], random_state=s); Xt, yt = cap(Xa[tr], Y[a][tr], 40000, s); m = XGB(s).fit(Xt, yt)
            ref = Xt[np.random.RandomState(s).choice(len(Xt), 3000, replace=False)]; p_ref = m.predict_proba(Xa[ho])[:, 1]
            for f in (0, .1, .25, .5, .75, 1.0):
                rng = np.random.RandomState(s + int(f * 100)); n = 3000; nb = int(n * f); i1 = rng.choice(ho, n - nb, replace=False); i2 = rng.choice(len(Xb), nb, replace=False) if nb else np.array([], int)
                Xe = np.vstack([Xa[i1], Xb[i2]]); ye = np.r_[Y[a][i1], Y[b][i2]]
                if len(set(ye)) < 2: continue
                p = m.predict_proba(Xe)[:, 1]; ks = np.mean([ks_2samp(ref[:, j], Xe[:, j]).statistic for j in range(Xe.shape[1])])
                rows.append(dict(pair=f'{a}->{b}', seed=s, frac_shifted=f, auc=roc_auc_score(ye, p), ks_mean=ks, mean_conf=float(np.mean(np.abs(p - .5) * 2)), attack_rate_pred=float((p > .5).mean()), attack_rate_shift=abs(float((p > .5).mean()) - float((p_ref > .5).mean())), score_ks=ks_2samp(p_ref, p).statistic))
    R = pd.DataFrame(rows); R.to_csv(f'{OUT}/drift.csv', index=False)
    out = {c: dict(spearman_vs_auc=float(spearmanr(R[c], R.auc)[0])) for c in ['ks_mean', 'mean_conf', 'attack_rate_shift', 'score_ks']}
    for c in out: out[c]['within_pair_mean_spearman'] = float(np.nanmean([spearmanr(g[c], g.auc)[0] for _, g in R.groupby(['pair', 'seed']) if g[c].nunique() > 1]))
    json.dump(out, open(f'{OUT}/drift_summary.json', 'w'), indent=1); print(json.dumps(out, indent=1)); print(R.groupby('frac_shifted')[['auc', 'ks_mean', 'mean_conf', 'score_ks']].mean().round(3).to_string())

if STAGE in ('evasion', 'all'):
    CTRL = ['IN_BYTES', 'OUT_BYTES', 'IN_PKTS', 'OUT_PKTS', 'FLOW_DURATION_MILLISECONDS', 'DURATION_IN', 'DURATION_OUT', 'SRC_TO_DST_SECOND_BYTES', 'DST_TO_SRC_SECOND_BYTES', 'SRC_TO_DST_AVG_THROUGHPUT', 'DST_TO_SRC_AVG_THROUGHPUT',
            'NUM_PKTS_UP_TO_128_BYTES', 'NUM_PKTS_128_TO_256_BYTES', 'NUM_PKTS_256_TO_512_BYTES', 'NUM_PKTS_512_TO_1024_BYTES', 'NUM_PKTS_1024_TO_1514_BYTES', 'LONGEST_FLOW_PKT', 'SHORTEST_FLOW_PKT', 'MIN_IP_PKT_LEN', 'MAX_IP_PKT_LEN']
    ci = [FEAT.index(c) for c in CTRL]; rows = []
    def perturb(X, eps, rng, ncand=100):
        n, d = X.shape; C = np.repeat(X[:, None, :], ncand, 1).copy()
        for j in range(ncand):
            sub = rng.choice(ci, 4, replace=False); C[:, j, sub] = np.maximum(0, C[:, j, sub] + rng.uniform(-eps, eps, (n, 4)))
        return C
    for k in DS:
        X, y = L[k], Y[k]; tr, ts = train_test_split(np.arange(len(y)), test_size=.3, stratify=y, random_state=0); mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9; zz = lambda A: (A - mu) / sd
        models = {'xgb': XGB(0).fit(zz(X[tr]), y[tr]), 'rf': RandomForestClassifier(100, n_jobs=2, min_samples_leaf=2, random_state=0).fit(zz(X[tr]), y[tr]), 'logreg': LogisticRegression(max_iter=2000).fit(zz(X[tr]), y[tr])}
        rng = np.random.RandomState(0)
        for eps in (0.2, 0.5, 1.0):   # adversarial-trained xgb: augment train attacks with perturbed copies (eps=1.0 candidate with lowest score under the base model)
            pass
        trA = tr[y[tr] == 1][:6000]; C = perturb(X[trA], 1.0, rng, 20); pc = models['xgb'].predict_proba(zz(C.reshape(-1, X.shape[1])))[:, 1].reshape(len(trA), -1); adv = C[np.arange(len(trA)), pc.argmin(1)]
        models['xgb_advtrain'] = XGB(0).fit(zz(np.vstack([X[tr], adv])), np.r_[y[tr], np.ones(len(adv), int)])
        att = ts[y[ts] == 1]; att = att[rng.choice(len(att), min(300, len(att)), replace=False)]
        for nm, m in models.items():
            p0 = m.predict_proba(zz(X[att]))[:, 1]; det = p0 >= .5
            for eps in (0.2, 0.5, 1.0):
                C = perturb(X[att][det], eps, rng, 100); pmin = m.predict_proba(zz(C.reshape(-1, X.shape[1])))[:, 1].reshape(det.sum(), -1).min(1)
                rows.append(dict(dataset=k, model=nm, eps_log1p=eps, clean_recall=float(det.mean()), evasion_success=float((pmin < .5).mean()), n_attacks=int(det.sum())))
    R = pd.DataFrame(rows); R.to_csv(f'{OUT}/evasion.csv', index=False); print(R.pivot_table(index=['model', 'eps_log1p'], columns='dataset', values='evasion_success').round(3).to_string())

if STAGE in ('features', 'all'):
    imp = {}
    for k in DS:
        tr, _ = train_test_split(np.arange(len(Y[k])), test_size=.3, stratify=Y[k], random_state=0); m = XGBClassifier(n_estimators=150, max_depth=6, n_jobs=2, importance_type='gain', eval_metric='logloss').fit(Z(L[k])[tr], Y[k][tr]); imp[k] = pd.Series(m.feature_importances_, index=FEAT)
    I = pd.DataFrame(imp); out = {'top5_per_dataset': {k: I[k].sort_values(ascending=False).head(5).round(3).to_dict() for k in I}}
    out['importance_rank_spearman'] = {f'{a}-{b}': float(spearmanr(I[a], I[b])[0]) for a, b in [('UNSW', 'TON'), ('UNSW', 'CIC18'), ('TON', 'CIC18')]}
    out['top10_overlap'] = {f'{a}-{b}': len(set(I[a].nlargest(10).index) & set(I[b].nlargest(10).index)) for a, b in [('UNSW', 'TON'), ('UNSW', 'CIC18'), ('TON', 'CIC18')]}
    sh = {}
    for a, b in [('UNSW', 'TON'), ('UNSW', 'CIC18'), ('TON', 'CIC18')]:
        ks = pd.Series({f: ks_2samp(L[a][Y[a] == 0][:, j], L[b][Y[b] == 0][:, j]).statistic for j, f in enumerate(FEAT)}); sh[f'{a}-{b}'] = ks.sort_values(ascending=False).head(6).round(2).to_dict()
    out['benign_benign_ks_top6'] = sh; json.dump(out, open(f'{OUT}/feature_stability.json', 'w'), indent=1); I.to_csv(f'{OUT}/feature_importance.csv'); print(json.dumps(out, indent=1))
