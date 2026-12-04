"""Adaptive classical bound for setting S* with 8/16/32 in-plane axes (finer axes = stronger classical side)."""
import pandas as pd
from qadv.qstate.sweep import nodes
from qadv.qstate import adaptive as ad
from qadv.qstate.bounds import helstrom, rho_pow
c, a = nodes(0.3, 0.02, 0.7, 1.0, 'rotate', 24, 8, 16); rows = []
for N in (2, 3, 4):
    H = helstrom(rho_pow(c, N, chunk=200), rho_pow(a, N, chunk=200))
    for AX in (8, 16, 32):
        ad.AXES = AX; A = ad.adaptive_error(c, a, N); rows.append(dict(N=N, axes=AX, helstrom=H, adaptive=A, gap=A - H)); print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv('results/qadv/qstate_confirm_axes.csv', index=False)
