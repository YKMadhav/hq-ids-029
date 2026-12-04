"""Train the shallow VQC on the class-averaged states and export parameters for the hardware script."""
import json, numpy as np
from qadv.qstate.bounds import prior, rho_pow, vqc_error, helstrom, classical_bound
clean, att = prior(1); out = {}
for N, L in ((2, 2), (3, 4)):
    r0, r1 = rho_pow(clean, N), rho_pow(att, N); err, th = vqc_error(r0, r1, N, L, restarts=10, steps=600, return_theta=True)
    C, alloc = classical_bound(clean, att, N)
    out[f"N{N}_L{L}"] = dict(N=N, L=L, theta=th, ideal_vqc_error=err, classical_bound=C, helstrom=helstrom(r0, r1))
    print(N, L, err, C)
json.dump(out, open('qadv/qstate/trained_params.json', 'w'), indent=1)
