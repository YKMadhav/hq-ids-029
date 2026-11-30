"""Accuracy-per-parameter comparison (see PARAM_BUDGET_PREREGISTRATION.md)."""
import sys, time, numpy as np, pandas as pd, torch, torch.nn as nn
from qadv.common import load_unsw, seed_everything
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, accuracy_score
torch.set_num_threads(1)
NQ, SEEDS, NTR, NVA = 4, range(10), 6000, 1500
import os
LAYERS = [int(x) for x in os.environ.get('LAYERS', '1,2,4,8,16,24').split(',')]          # VQC params = 8L + 5

class VQC(nn.Module):
    def __init__(s, L):
        super().__init__(); s.L = L
        s.th = nn.Parameter(0.1 * torch.randn(L, NQ, 2)); s.head = nn.Linear(NQ, 1)
        idx = torch.arange(2 ** NQ); s.bits = torch.stack([(idx >> (NQ - 1 - q)) & 1 for q in range(NQ)], 1)  # (16,NQ)
        s.cz = 1 - 2 * ((s.bits[:, list(range(NQ))] * s.bits[:, [(q + 1) % NQ for q in range(NQ)]]).sum(1) % 2)
    def gate(s, psi, q, U):                         # psi (B,2,..,2) complex; U (B,2,2) or (2,2)
        psi = psi.movedim(q + 1, 1); sh = psi.shape
        out = torch.einsum('bij,bj...->bi...', U, psi.reshape(sh[0], 2, -1)) if U.dim() == 3 else torch.einsum('ij,bj...->bi...', U, psi.reshape(sh[0], 2, -1))
        return out.reshape(sh).movedim(1, q + 1)
    @staticmethod
    def rx(a): c, s = torch.cos(a / 2), torch.sin(a / 2); z = torch.zeros_like(c); return torch.stack([torch.stack([c + 0j, -1j * s], -1), torch.stack([-1j * s, c + 0j], -1)], -2)
    @staticmethod
    def ry(a): c, s = torch.cos(a / 2), torch.sin(a / 2); return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2).to(torch.cfloat)
    @staticmethod
    def rz(a): e = torch.exp(-0.5j * a); return torch.stack([torch.stack([e, torch.zeros_like(e)], -1), torch.stack([torch.zeros_like(e), e.conj()], -1)], -2)
    def forward(s, x):
        B = x.shape[0]; psi = torch.zeros((B,) + (2,) * NQ, dtype=torch.cfloat); psi.view(B, -1)[:, 0] = 1
        for l in range(s.L):
            for q in range(NQ):
                psi = s.gate(psi, q, s.rx(x[:, 2 * q])); psi = s.gate(psi, q, s.ry(x[:, 2 * q + 1]))
                psi = s.gate(psi, q, s.ry(s.th[l, q, 0])); psi = s.gate(psi, q, s.rz(s.th[l, q, 1]))
            psi = (psi.reshape(B, -1) * s.cz.to(torch.cfloat)).reshape(psi.shape)
        p = psi.reshape(B, -1).abs() ** 2
        ez = (p.unsqueeze(-1) * (1 - 2 * s.bits.float())).sum(1)
        return s.head(ez).squeeze(-1)

class RFF(nn.Module):
    def __init__(s, D, scale=1.0):
        super().__init__(); s.register_buffer('W', scale * torch.randn(8, D)); s.register_buffer('b', 2 * np.pi * torch.rand(D)); s.lin = nn.Linear(D, 1)
    def forward(s, x): return s.lin(torch.cos(x @ s.W + s.b)).squeeze(-1)

class TrainFourier(nn.Module):
    def __init__(s, D):
        super().__init__(); s.W = nn.Parameter(torch.randn(8, D)); s.b = nn.Parameter(2 * np.pi * torch.rand(D)); s.lin = nn.Linear(D, 1)
    def forward(s, x): return s.lin(torch.cos(x @ s.W + s.b)).squeeze(-1)

class MLP(nn.Module):
    def __init__(s, h): super().__init__(); s.n = nn.Sequential(nn.Linear(8, h), nn.Tanh(), nn.Linear(h, 1))
    def forward(s, x): return s.n(x).squeeze(-1)

def nparams(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)

def make_models(P, L):
    out = {'VQC': VQC(L), 'RFF': RFF(max(P - 1, 1)), 'TrainFourier': TrainFourier(max((P - 1) // 10, 1)), 'MLP': MLP(max((P - 1) // 10, 1))}
    return out

def fit(m, Xtr, ytr, Xva, yva, lr, epochs):
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=lr); lossf = nn.BCEWithLogitsLoss()
    best, state = -1, None
    for e in range(epochs):
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 1000):
            b = perm[i:i + 1000]; opt.zero_grad(); lossf(m(Xtr[b]), ytr[b]).backward(); opt.step()
        if e % 5 == 4 or e == epochs - 1:
            with torch.no_grad(): a = roc_auc_score(yva.numpy(), m(Xva).numpy())
            if a > best: best, state = a, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(state); return best

def prep(Xa, ya, Xt, seed):
    rng = np.random.RandomState(seed); idx = np.concatenate([rng.choice(np.where(ya == c)[0], int((NTR + NVA) * (ya == c).mean()), replace=False) for c in (0, 1)])
    idx = rng.permutation(idx); tr, va = idx[:NTR], idx[NTR:NTR + NVA]
    s1 = MinMaxScaler().fit(Xa[tr]); pca = PCA(8, random_state=seed).fit(s1.transform(Xa[tr]))
    s2 = MinMaxScaler((0, np.pi)).fit(pca.transform(s1.transform(Xa[tr])))
    f = lambda A: torch.tensor(np.clip(s2.transform(pca.transform(np.clip(s1.transform(A), -1, 2))), 0, np.pi), dtype=torch.float32)
    return f(Xa[tr]), torch.tensor(ya[tr], dtype=torch.float32), f(Xa[va]), torch.tensor(ya[va], dtype=torch.float32), f(Xt)

def main(seeds, epochs, out):
    Xa, ya, _, num = load_unsw('data/UNSW_NB15_training-set.csv')
    Xt_, yt, _, num_t = load_unsw('data/UNSW_NB15_testing-set.csv')
    assert num == num_t; rows = pd.read_csv(out).to_dict('records') if os.path.exists(out) else []
    done = {(r['seed'], r['budget'], r['model']) for r in rows}
    for seed in seeds:
        seed_everything(seed); Xtr, ytr, Xva, yva, Xte = prep(Xa, ya, Xt_, seed)
        for L in LAYERS:
            P = 8 * L + 5
            for name in ['VQC', 'RFF', 'TrainFourier', 'MLP']:
                if (seed, P, name) in done: continue
                best = None
                for lr in (0.02, 0.1):
                    torch.manual_seed(seed); m = make_models(P, L)[name]; t0 = time.time()
                    va = fit(m, Xtr, ytr, Xva, yva, lr, epochs)
                    if best is None or va > best[0]: best = (va, lr, m, time.time() - t0)
                va, lr, m, tt = best
                with torch.no_grad():
                    t1 = time.time(); sc = m(Xte[:1000]); lat = (time.time() - t1) / 1000 * 1e6
                    s = m(Xte).numpy(); sv = m(Xva).numpy()
                thr = np.quantile(sv, 1 - float(yva.mean()))
                rows.append(dict(seed=seed, budget=P, model=name, n_params=nparams(m), lr=lr, val_auc=va, test_auc=roc_auc_score(yt, s),
                                 test_acc=accuracy_score(yt, (s > thr).astype(int)), latency_us=lat, fit_s=tt))
                print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)

if __name__ == '__main__':
    a = sys.argv; main([int(x) for x in a[1].split(',')], int(a[2]), a[3])
