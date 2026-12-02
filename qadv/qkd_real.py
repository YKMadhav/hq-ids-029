"""Real QKD telemetry (benign, rmnigm/qber-forecasting data.csv) + injected attacks. See QKD_REAL_PREREGISTRATION.md.
usage: python -m qadv.qkd_real DATA_CSV SEEDS OUT_CSV"""
import sys, numpy as np, pandas as pd
from qadv.qkd_eval import run_models, seed_everything
ATT = ['intercept', 'decoy_violation', 'blinding']
COLS = ['e_mu', 'e_nu1', 'e_nu2', 'lq_mu', 'lq_nu1', 'lq_nu2', 'r1', 'r2']

def windows(path):
    d = pd.read_csv(path); run = (d.id != d.id.shift()).cumsum(); g = d.groupby(run, sort=True)
    m = g[['e_mu_current', 'e_nu_1', 'e_nu_2', 'q_mu', 'q_nu1', 'q_nu2']].median()
    return m.rename(columns={'e_mu_current': 'e_mu', 'e_nu_1': 'e_nu1', 'e_nu_2': 'e_nu2'}).reset_index(drop=True), g.size().to_numpy()

def feats(w):
    return np.stack([w.e_mu, w.e_nu1, w.e_nu2, np.log(w.q_mu), np.log(w.q_nu1), np.log(w.q_nu2), w.q_nu1 / w.q_mu, w.q_nu2 / w.q_nu1], 1)

def inject(w, kind, rng):
    w = w.copy(); n = len(w)
    if kind == 'intercept':
        f = rng.uniform(0.01, 0.10, n)
        for c in ('e_mu', 'e_nu1', 'e_nu2'): w[c] = np.clip(w[c] + 0.25 * f, 0, 0.5)
    elif kind == 'decoy_violation':
        a = rng.uniform(0.03, 0.20, n); w['q_nu1'] *= (1 - a); w['q_nu2'] *= (1 - a)
    else:
        b = rng.uniform(0.005, 0.15, n)
        for c in ('q_nu1', 'q_nu2'): w[c] = (1 - b) * w[c] + b * w['q_mu']
        for c in ('e_mu', 'e_nu1', 'e_nu2'): w[c] = (1 - b) * w[c] + b * 0.01
    return w

def build(w, idx, rng, kinds):
    """half of the windows stay benign, half are attacked (each real window used once)."""
    idx = rng.permutation(idx); h = len(idx) // 2; ben, att = idx[:h], idx[h:]
    wb = w.iloc[ben]; k = rng.choice(kinds, len(att)); parts = [feats(wb)]; ys = [np.zeros(len(wb), int)]; tags = [np.array(['benign'] * len(wb))]
    for kind in kinds:
        sel = att[k == kind]
        if len(sel): parts.append(feats(inject(w.iloc[sel], kind, rng))); ys.append(np.ones(len(sel), int)); tags.append(np.array([kind] * len(sel)))
    return np.concatenate(parts), np.concatenate(ys), np.concatenate(tags)

def main(path, seeds, out):
    w, sizes = windows(path); n = len(w); cut = int(0.6 * n); tr_idx, te_idx = np.arange(cut), np.arange(cut, n); rows = []
    print('windows', n, 'train', cut, 'test', n - cut, flush=True)
    for seed in seeds:
        seed_everything(seed); rng = np.random.RandomState(500 + seed)
        Xtr, ytr, _ = build(w, tr_idx, rng, ATT); Xte, yte, _ = build(w, te_idx, rng, ATT)
        for k, (auc, fpr) in run_models(Xtr, ytr, Xte, yte).items():
            rows.append(dict(seed=seed, task='T1', held_out='-', model=k, auc=auc, fpr95=fpr)); print(rows[-1], flush=True)
        for h in ATT:
            Xa, ya, _ = build(w, tr_idx, rng, [a for a in ATT if a != h]); Xb, yb, _ = build(w, te_idx, rng, [h])
            for k, (auc, fpr) in run_models(Xa, ya, Xb, yb).items():
                rows.append(dict(seed=seed, task='T2', held_out=h, model=k, auc=auc, fpr95=fpr)); print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)

if __name__ == '__main__':
    main(sys.argv[1], [int(x) for x in sys.argv[2].split(',')], sys.argv[3])
