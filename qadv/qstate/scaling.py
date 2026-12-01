"""POST HOC: how the Helstrom-vs-classical gap scales with N (not pre-registered).
Classical bound restricted to allocations over at most two in-plane axes (8 axes) for N > 4; for N <= 4 the full search in bounds.py found the all-X allocation optimal."""
import sys, itertools, math, numpy as np, pandas as pd
from qadv.qstate.bounds import prior, helstrom, rho_pow
torch_threads = 1

def sym_rho(xz, N, chunk=200):
    return rho_pow(xz, N, chunk=chunk)

def cls_bound(clean, att, N, axes=8):
    ang = np.arange(axes) * np.pi / axes
    pc = lambda xz: np.clip(0.5 * (1 + xz[:, 0, None] * np.cos(ang)[None] + xz[:, 1, None] * np.sin(ang)[None]), 0, 1)
    Pc, Pa = pc(clean), pc(att); best = (1.0, None)
    allocs = [m for m in itertools.combinations_with_replacement(range(axes), N) if len(set(m)) <= 2]
    for alloc in allocs:
        m = np.bincount(alloc, minlength=axes); used = [a for a in range(axes) if m[a] > 0]; L = []
        for P in (Pc, Pa):
            tab = None
            for a in used:
                k = np.arange(m[a] + 1); comb = np.array([math.comb(m[a], int(kk)) for kk in k])
                pm = comb[None] * P[:, a, None] ** k[None] * (1 - P[:, a, None]) ** (m[a] - k)[None]
                tab = pm if tab is None else (tab[:, :, None] * pm[:, None, :]).reshape(len(P), -1)
            L.append(tab.mean(0))
        e = 0.5 * np.minimum(L[0], L[1]).sum()
        if e < best[0]: best = (e, tuple(int(x) for x in m))
    return best

if __name__ == '__main__':
    clean, att = prior(1); rows = []
    for N in [int(x) for x in sys.argv[1].split(',')]:
        H = helstrom(sym_rho(clean, N), sym_rho(att, N)); C, al = cls_bound(clean, att, N)
        rows.append(dict(N=N, helstrom=H, classical=C, gap=C - H, alloc=str(al))); print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv('results/qadv/qstate_scaling.csv', index=False)
