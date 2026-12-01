"""Held-out setting H*: adaptive classical bound with finer axes (robustness of the held-out result)."""
import sys, pandas as pd
from qadv.qstate.sweep import nodes
from qadv.qstate import adaptive as ad
from qadv.qstate.bounds import helstrom, rho_pow
c, a = nodes(0.20, 0.12, 0.5, 0.9, 'rotate', 24, 8, 16); rows = []
for N, axl in ((3, (64, 128)), (4, (64,))):
    H = helstrom(rho_pow(c, N, chunk=200), rho_pow(a, N, chunk=200))
    for AX in axl:
        ad.AXES = AX; A = ad.adaptive_error(c, a, N); rows.append(dict(N=N, axes=AX, helstrom=H, adaptive=A, gap=A - H)); print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv('results/qadv/qstate_heldout_axes.csv', index=False)
