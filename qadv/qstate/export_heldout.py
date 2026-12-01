import json
from qadv.qstate.sweep import nodes
from qadv.qstate.bounds import rho_pow, vqc_error, helstrom
c, a = nodes(0.20, 0.12, 0.5, 0.9, 'rotate', 24, 8, 16); out = json.load(open('qadv/qstate/trained_params.json'))
for N, L in ((3, 6), (4, 8)):
    r0, r1 = rho_pow(c, N, chunk=200), rho_pow(a, N, chunk=200); err, th = vqc_error(r0, r1, N, L, restarts=10, steps=600, return_theta=True)
    out[f'H{N}_L{L}'] = dict(N=N, L=L, theta=th, ideal_vqc_error=err, helstrom=helstrom(r0, r1), classical_bound=None,
                             prior=dict(attack='rotate', dmax=0.20, pmax=0.12, flo=0.5, fhi=0.9)); print(N, L, err, flush=True)
json.dump(out, open('qadv/qstate/trained_params.json', 'w'), indent=1)
