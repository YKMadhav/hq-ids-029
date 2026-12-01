"""Confirmation checks for setting S* (see CONFIRMATION_PREREGISTRATION.md)."""
import sys, numpy as np, pandas as pd
from qadv.qstate.sweep import nodes
from qadv.qstate.bounds import helstrom, rho_pow, classical_bound, vqc_error
from qadv.qstate import adaptive as ad

def main(nd=24, npp=8, nf=16, out='results/qadv/qstate_confirm.csv'):
    clean, att = nodes(0.3, 0.02, 0.7, 1.0, 'rotate', nd, npp, nf); rows = []
    for N in (2, 3, 4):
        r0, r1 = rho_pow(clean, N, chunk=200), rho_pow(att, N, chunk=200); H = helstrom(r0, r1)
        C8 = classical_bound(clean, att, N, axes=8)[0]; A8 = ad.adaptive_error(clean, att, N); C24 = classical_bound(clean, att, N, axes=24)[0]
        row = dict(N=N, helstrom=H, fixed8=C8, adaptive8=A8, fixed24=C24, gap_adaptive=A8 - H, gap_fixed24=C24 - H)
        for L in (1, 2, 3, 4): row[f'vqc_L{L}'] = vqc_error(r0, r1, N, L, restarts=10, steps=600)
        row['best_vqc'] = min(row[f'vqc_L{L}'] for L in (1, 2, 3, 4)); row['vqc_vs_bestclassical'] = min(A8, C24) - row['best_vqc']
        rows.append(row); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)

if __name__ == '__main__':
    main()
