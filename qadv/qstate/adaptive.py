"""POST HOC (asked for by the user): exact Bayes error of ADAPTIVE single-copy strategies.
Copies are measured one at a time along any of 8 in-plane axes; the next axis may depend on all earlier outcomes.
Dynamic programme over sufficient statistics (counts of (axis, outcome) pairs). Same prior as PREREGISTRATION.md."""
import sys, numpy as np, pandas as pd
from functools import lru_cache
from qadv.qstate.bounds import helstrom, rho_pow

D_MAX, P_MAX, F_LO, F_HI = 0.30, 0.15, 0.05, 0.30
AXES = 8

def nodes(nd, npp, nf):
    mid = lambda a, b, n: a + (np.arange(n) + .5) * (b - a) / n
    d, p, f = mid(0, D_MAX, nd), mid(0, P_MAX, npp), mid(F_LO, F_HI, nf)
    D, P = np.meshgrid(d, p, indexing='ij'); D3, P3, F3 = np.meshgrid(d, p, f, indexing='ij')
    clean = np.stack([((1 - P) * np.cos(D)).ravel(), ((1 - P) * np.sin(D)).ravel()], 1)
    att = np.stack([((1 - F3) * (1 - P3) * np.cos(D3)).ravel(), ((1 - P3) * np.sin(D3)).ravel()], 1)
    return clean, att

def adaptive_error(clean, att, N):
    ang = np.arange(AXES) * np.pi / AXES
    pp = lambda xz: np.clip(0.5 * (1 + xz[:, :1] * np.cos(ang)[None] + xz[:, 1:] * np.sin(ang)[None]), 0, 1)  # (S, axes)
    Pc, Pa = pp(clean), pp(att); w0 = np.full(len(clean), 1 / len(clean)); w1 = np.full(len(att), 1 / len(att)); memo = {}
    def V(key, left, a0, a1):
        if left == 0: return 0.5 * min(a0.sum(), a1.sum())
        if key in memo: return memo[key]
        best = 1e9
        for ax in range(AXES):
            tot = 0.0
            for o in (0, 1):
                k2 = list(key); k2[2 * ax + o] += 1; k2 = tuple(k2)
                f0 = Pc[:, ax] if o == 0 else 1 - Pc[:, ax]; f1 = Pa[:, ax] if o == 0 else 1 - Pa[:, ax]
                tot += V(k2, left - 1, a0 * f0, a1 * f1)
            best = min(best, tot)
        memo[key] = best; return best
    return V(tuple([0] * (2 * AXES)), N, w0, w1)

if __name__ == '__main__':
    nd, npp, nf = (int(x) for x in sys.argv[2].split(',')); Ns = [int(x) for x in sys.argv[1].split(',')]
    clean, att = nodes(nd, npp, nf); rows = []
    for N in Ns:
        H = helstrom(rho_pow(clean, N, chunk=200), rho_pow(att, N, chunk=200)); A = adaptive_error(clean, att, N)
        rows.append(dict(N=N, helstrom=H, adaptive=A, gap_adaptive_vs_helstrom=A - H, grid=f'{nd}x{npp}x{nf}')); print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(f'results/qadv/qstate_adaptive_{nd}_{npp}_{nf}.csv', index=False)
