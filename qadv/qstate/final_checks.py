"""Final checks per FINAL_PREREGISTRATION.md. usage: final_checks.py part"""
import sys, time, numpy as np, pandas as pd
from qadv.qstate.sweep import nodes
from qadv.qstate import adaptive as ad
from qadv.qstate.bounds import helstrom, rho_pow, vqc_error
part = sys.argv[1]
if part == '1':
    c, a = nodes(0.3, 0.02, 0.7, 1.0, 'rotate', 24, 8, 16); rows = []
    for N, axl in ((2, (8, 16, 32, 64, 128)), (3, (8, 16, 32, 64)), (4, (8, 16, 32, 64))):
        H = helstrom(rho_pow(c, N, chunk=200), rho_pow(a, N, chunk=200))
        for AX in axl:
            ad.AXES = AX; t = time.time(); A = ad.adaptive_error(c, a, N); rows.append(dict(N=N, axes=AX, helstrom=H, adaptive=A, gap=A - H, sec=time.time() - t)); print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv('results/qadv/qstate_final1.csv', index=False)
elif part == '2':
    sw = pd.read_csv('results/qadv/qstate_sweep.csv'); g = sw[sw.N == 4].copy()
    g = g[~((g.attack == 'rotate') & (g.dmax == 0.3) & (g.pmax == 0.02) & (g.f_lo == 0.7))].sort_values('gap', ascending=False).head(6); rows = []
    for _, r in g.iterrows():
        c, a = nodes(r.dmax, r.pmax, r.f_lo, r.f_hi, r.attack, 24, 8, 16)
        for N in (2, 3, 4):
            r0, r1 = rho_pow(c, N, chunk=200), rho_pow(a, N, chunk=200); H = helstrom(r0, r1); ad.AXES = 32; A = ad.adaptive_error(c, a, N)
            V = min(vqc_error(r0, r1, N, L, restarts=6, steps=500) for L in (2, 4))
            rows.append(dict(attack=r.attack, dmax=r.dmax, pmax=r.pmax, f_lo=r.f_lo, f_hi=r.f_hi, N=N, helstrom=H, adaptive32=A, gap=A - H, vqc=V, vqc_better_by=A - V)); print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv('results/qadv/qstate_final2.csv', index=False)
else:
    c, a = nodes(0.3, 0.02, 0.7, 1.0, 'rotate', 12, 6, 10); rows = []
    for N in (5, 6):
        H = helstrom(rho_pow(c, N, chunk=100), rho_pow(a, N, chunk=100)); ad.AXES = 16; t = time.time(); A = ad.adaptive_error(c, a, N)
        rows.append(dict(N=N, axes=16, helstrom=H, adaptive_upper=A, gap_upper=A - H, sec=time.time() - t)); print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv('results/qadv/qstate_final3.csv', index=False)
