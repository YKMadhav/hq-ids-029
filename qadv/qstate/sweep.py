"""POST HOC sensitivity sweep over the prior / attack model (not pre-registered; same 0.005 bar as PREREGISTRATION.md).
Attack types: 'dephase' (original: x shrunk by 1-f), 'depol' (attack = extra depolarising, shrinks x and z by 1-f),
'rotate' (attack adds rotation angle f about Y). Gap = best single-copy Bayes error minus Helstrom error."""
import sys, itertools, numpy as np, pandas as pd
from qadv.qstate.bounds import helstrom, rho_pow, classical_bound
from qadv.qstate.scaling import cls_bound

def nodes(dmax, pmax, flo, fhi, attack, nd=16, npp=12, nf=12):
    mid = lambda a, b, n: a + (np.arange(n) + .5) * (b - a) / n if b > a else np.full(n, a)
    d, p, f = mid(0, dmax, nd), mid(0, pmax, npp), mid(flo, fhi, nf)
    D, P = np.meshgrid(d, p, indexing='ij'); D3, P3, F3 = np.meshgrid(d, p, f, indexing='ij')
    clean = np.stack([((1 - P) * np.cos(D)).ravel(), ((1 - P) * np.sin(D)).ravel()], 1)
    if attack == 'dephase': att = np.stack([((1 - F3) * (1 - P3) * np.cos(D3)).ravel(), ((1 - P3) * np.sin(D3)).ravel()], 1)
    elif attack == 'depol': att = np.stack([((1 - F3) * (1 - P3) * np.cos(D3)).ravel(), ((1 - F3) * (1 - P3) * np.sin(D3)).ravel()], 1)
    else: att = np.stack([((1 - P3) * np.cos(D3 + F3)).ravel(), ((1 - P3) * np.sin(D3 + F3)).ravel()], 1)
    return clean, att

def main(attacks, out, Ns=(2, 4, 6)):
    rows = []
    for attack, dmax, pmax, (flo, fhi) in itertools.product(attacks, (0.0, 0.1, 0.3, 0.6), (0.02, 0.08, 0.15, 0.3), ((0.01, 0.05), (0.05, 0.3), (0.3, 0.7), (0.7, 1.0))):
        clean, att = nodes(dmax, pmax, flo, fhi, attack)
        for N in Ns:
            H = helstrom(rho_pow(clean, N, chunk=200), rho_pow(att, N, chunk=200))
            C = classical_bound(clean, att, N)[0] if N <= 4 else cls_bound(clean, att, N)[0]
            rows.append(dict(attack=attack, dmax=dmax, pmax=pmax, f_lo=flo, f_hi=fhi, N=N, helstrom=H, classical=C, gap=C - H))
        pd.DataFrame(rows).to_csv(out, index=False)
    return pd.DataFrame(rows)

if __name__ == '__main__':
    main(sys.argv[1].split(','), sys.argv[2])
