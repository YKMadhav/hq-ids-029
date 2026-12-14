"""Direction 1: do source-invariant representations improve leave-one-source-out transfer? Four NetFlow-v3 sources.
Train on 3 sources (balanced pools, 12,000 flows), test on the 4th (its balanced pool minus 300 benign reference flows). 5 seeds.
Methods: raw | drop top-m source-identifying features (m=5,10,20; ranking learnt on TRAINING sources only) | benign-referenced
normalisation (each source scaled by its own benign median/IQR; the target uses 300 labelled benign flows) | both | DANN (gradient-reversal MLP) | MLP without adversary.
Diagnostic: how well can the source still be read from benign flows in the representation each method uses."""
import os, sys, numpy as np, pandas as pd, xgboost as xgb, torch, torch.nn as nn
_r = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f'{_r}/benchmark'); import bcommon3 as B
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
torch.set_num_threads(2); D = B.load(); COLS = B.feats(D['NF3_UNSW']); X = {s: B.X_of(D[s], COLS) for s in B.SRC}; NF = len(COLS)
auc = lambda y, p: float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float('nan')
XG = lambda seed, n=150: xgb.XGBClassifier(n_estimators=n, max_depth=6, learning_rate=.1, subsample=.8, colsample_bytree=.8, tree_method='hist', n_jobs=2, random_state=seed, verbosity=0)
NTR, NCAL, SHOT_W, SEEDS = 12000, 300, 10.0, 5
def bnorm(Z, ref): med = np.median(ref, 0); iqr = np.percentile(ref, 75, 0) - np.percentile(ref, 25, 0); return (Z - med) / np.where(iqr > 1e-9, iqr, 1.0)
class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam): ctx.lam = lam; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -ctx.lam * g, None
class Net(nn.Module):
    def __init__(s, nd): super().__init__(); s.enc = nn.Sequential(nn.Linear(NF, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU()); s.cls = nn.Linear(32, 2); s.dom = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, nd))
def train_net(Xtr, ytr, dtr, nd, adv, seed, epochs=15):
    torch.manual_seed(seed); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; net = Net(nd); opt = torch.optim.Adam(net.parameters(), 2e-3)
    Xt, yt, dt = torch.tensor((Xtr - mu) / sd, dtype=torch.float32), torch.tensor(ytr), torch.tensor(dtr); n = len(yt); tot = epochs * ((n + 255) // 256); it = 0
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 256):
            b = perm[i:i + 256]; z = net.enc(Xt[b]); loss = nn.functional.cross_entropy(net.cls(z), yt[b])
            if adv: lam = 2 / (1 + np.exp(-10 * it / tot)) - 1; loss = loss + nn.functional.cross_entropy(net.dom(GRL.apply(z, lam)), dt[b])
            opt.zero_grad(); loss.backward(); opt.step(); it += 1
    net.eval(); return net, mu, sd
def src_acc(Zs, seed=0):   # Zs: list of benign matrices (one per source) -> 5-fold source-ID accuracy
    n = min(len(z) for z in Zs); n = min(n, 2500); rs = np.random.RandomState(seed); Z = np.vstack([z[rs.choice(len(z), n, replace=False)] for z in Zs]); y = np.repeat(np.arange(len(Zs)), n)
    p = cross_val_predict(XG(0, 80), Z, y, cv=StratifiedKFold(3, shuffle=True, random_state=0)); return float((p == y).mean())
rows = []; diag = []
for T in B.SRC:
    tr_src = [s for s in B.SRC if s != T]; dT = D[T]; yT = dT.Label.values; bal = np.flatnonzero((dT.pool == 'balanced').values); benT = bal[(dT.fam.values[bal] == 'Benign')]
    benS = {s: X[s][(D[s].fam == 'Benign').values] for s in tr_src}
    # ranking of source-identifying features learnt on TRAINING sources only
    nb = min(len(v) for v in benS.values()); nb = min(nb, 6000); rs0 = np.random.RandomState(0)
    Zb = np.vstack([benS[s][rs0.choice(len(benS[s]), nb, replace=False)] for s in tr_src]); yb_ = np.repeat(np.arange(3), nb); mm = XG(0, 100); mm.fit(Zb, yb_)
    gain = np.zeros(NF); 
    for k_, v in mm.get_booster().get_score(importance_type='gain').items(): gain[int(k_[1:])] = v
    rank = np.argsort(-gain); print(T, 'top source-identifying features:', [COLS[i] for i in rank[:5]], flush=True)
    for seed in range(SEEDS):
        rs = np.random.RandomState(seed); order = rs.permutation(bal); iben = order[(dT.fam.values[order] == 'Benign')]; cal = iben[:NCAL]; rest = np.setdiff1d(bal, cal)
        pool = np.vstack([X[s][(D[s].pool == 'balanced').values] for s in tr_src]); ypool = np.concatenate([D[s].Label.values[(D[s].pool == 'balanced').values] for s in tr_src]); dpool = np.concatenate([np.full(((D[s].pool == 'balanced').values).sum(), i) for i, s in enumerate(tr_src)])
        spool = np.concatenate([np.flatnonzero((D[s].pool == 'balanced').values) for s in tr_src]); srcid = dpool
        ii = rs.choice(len(ypool), NTR, replace=False); Xb, yb, db = pool[ii], ypool[ii], dpool[ii]
        # per-source benign reference for normalisation (training sources: their own benign flows)
        refs = [benS[s] for s in tr_src]; Xb_n = np.vstack([bnorm(Xb[db == i], refs[i]) for i in range(3)]); yb_n = np.concatenate([yb[db == i] for i in range(3)])
        ref_T = X[T][cal]; shots_order = rs.permutation(rest); shF = [i for i in shots_order if yT[i] == 1][:50]; shB = [i for i in shots_order if yT[i] == 0][:50]
        for k in [0, 50]:
            sh = np.array(shF[:k] + shB[:k], dtype=int); te_idx = np.setdiff1d(rest, sh); yte = yT[te_idx]; Xte = X[T][te_idx]; Xsh = X[T][sh]; ysh = yT[sh]
            w = np.r_[np.ones(len(yb)), np.full(len(sh), SHOT_W)] if k else np.ones(len(yb))
            def run(name, Xa, ya, Xs, Xt, w_):
                Xtr = np.vstack([Xa, Xs]) if k else Xa; ytr = np.r_[ya, ysh] if k else ya; m = XG(seed); m.fit(Xtr, ytr, sample_weight=w_); sc = m.predict_proba(Xt)[:, 1]
                rows.append(dict(target=T, seed=seed, k=k, method=name, auc=auc(yte, sc)))
            run('raw', Xb, yb, Xsh, Xte, w)
            for mdrop in (5, 10, 20):
                keep = np.sort(rank[mdrop:]); run(f'drop{mdrop}', Xb[:, keep], yb, Xsh[:, keep], Xte[:, keep], w)
            nrm = lambda Z: bnorm(Z, ref_T)
            run('benign_norm', Xb_n, yb_n, nrm(Xsh) if k else Xsh, nrm(Xte), np.r_[np.ones(len(yb_n)), np.full(len(sh), SHOT_W)] if k else np.ones(len(yb_n)))
            keep = np.sort(rank[10:]); run('benign_norm+drop10', Xb_n[:, keep], yb_n, nrm(Xsh)[:, keep] if k else Xsh[:, keep], nrm(Xte)[:, keep], np.r_[np.ones(len(yb_n)), np.full(len(sh), SHOT_W)] if k else np.ones(len(yb_n)))
            if k == 0:
                for name, adv in (('mlp_no_adversary', False), ('dann', True)):
                    net, mu, sd = train_net(Xb, yb, db, 3, adv, seed)
                    with torch.no_grad(): p = torch.softmax(net.cls(net.enc(torch.tensor((Xte - mu) / sd, dtype=torch.float32))), 1)[:, 1].numpy()
                    rows.append(dict(target=T, seed=seed, k=0, method=name, auc=auc(yte, p)))
                    if seed == 0:
                        lat = lambda Z: net.enc(torch.tensor((Z - mu) / sd, dtype=torch.float32)).detach().numpy()
                        diag.append(dict(target=T, rep=name, source_id_acc=src_acc([lat(benS[s]) for s in tr_src] + [lat(X[T][benT])]))); print(diag[-1], flush=True)
        if seed == 0:
            r_ = lambda f: [f(benS[s]) for s in tr_src] + [f(X[T][benT])]
            diag.append(dict(target=T, rep='raw', source_id_acc=src_acc(r_(lambda Z: Z))))
            for md in (10, 20): keep = np.sort(rank[md:]); diag.append(dict(target=T, rep=f'drop{md}', source_id_acc=src_acc(r_(lambda Z: Z[:, keep]))))
            diag.append(dict(target=T, rep='benign_norm', source_id_acc=src_acc([bnorm(benS[s], benS[s]) for s in tr_src] + [bnorm(X[T][benT], ref_T)])))
            print('diag', [d_ for d_ in diag if d_['target'] == T and d_['rep'] in ('raw', 'drop20', 'benign_norm')], flush=True)
    # in-domain attack-signal check for dropped features: train on the target's own balanced pool, features dropped
    for mdrop in (0, 10, 20):
        keep = np.sort(rank[mdrop:]); a = []; 
        for seed in range(2):
            rs = np.random.RandomState(seed); order = rs.permutation(bal); tr_, te_ = order[:NTR], order[NTR:]; m = XG(seed); m.fit(X[T][tr_][:, keep], yT[tr_]); a.append(auc(yT[te_], m.predict_proba(X[T][te_][:, keep])[:, 1]))
        rows.append(dict(target=T, seed=-1, k=-1, method=f'in_domain_drop{mdrop}', auc=float(np.mean(a))))
    pd.DataFrame(rows).to_csv('results/v3_invariant.csv', index=False); pd.DataFrame(diag).to_csv('results/v3_invariant_diag.csv', index=False); print(T, 'done', flush=True)
