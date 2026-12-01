"""Held-out confirmation, see HELDOUT_PREREGISTRATION.md."""
import time, pandas as pd
from qadv.qstate.sweep import nodes
from qadv.qstate import adaptive as ad
from qadv.qstate.bounds import helstrom, rho_pow, vqc_error
c, a = nodes(0.20, 0.12, 0.5, 0.9, 'rotate', 24, 8, 16); rows = []
for N in (2, 3, 4):
    r0, r1 = rho_pow(c, N, chunk=200), rho_pow(a, N, chunk=200); H = helstrom(r0, r1); ad.AXES = 32; A = ad.adaptive_error(c, a, N)
    Vs = {L: vqc_error(r0, r1, N, L, restarts=10, steps=600) for L in (2, 4, 6, 8)}; V = min(Vs.values())
    rows.append(dict(N=N, helstrom=H, adaptive32=A, gap=A - H, vqc=V, vqc_better_by=A - V, **{f'vqc_L{k}': v for k, v in Vs.items()})); print({k: round(v, 4) for k, v in rows[-1].items()}, flush=True)
    pd.DataFrame(rows).to_csv('results/qadv/qstate_heldout.csv', index=False)
