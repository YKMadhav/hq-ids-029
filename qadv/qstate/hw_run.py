"""Run the quantum-state link-monitoring experiment on a simulator or on IBM hardware.

Needs only: numpy, qiskit, qiskit-aer, qiskit-ibm-runtime.  See qadv/qstate/HARDWARE_GUIDE.md.

What it does (see PREREGISTRATION.md): for each of K random link instances per class (clean / attacked) the N received
qubits are prepared as pure states drawn so that, on average over instances, they reproduce the mixed-state ensemble
rho^{(x)N}.  Two decision procedures are then run on the same inputs:
  vqc      : the trained variational circuit, one measured qubit = the decision (collective processing of the N copies)
  classical: every copy measured in the X basis, decision from the number of '+' outcomes (Bayes-optimal rule from the prior)
Output: error = 0.5*(P(decide attack | clean) + P(decide clean | attack)) for both, with a bootstrap CI.
Ideal (noise-free) values: see qadv/qstate/trained_params.json (ideal_vqc_error, classical_bound).
"""
import argparse, json, math, os, sys, time
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector

D_MAX, P_MAX, F_LO, F_HI = 0.30, 0.15, 0.05, 0.30          # same priors as PREREGISTRATION.md
HERE = os.path.dirname(os.path.abspath(__file__))

DEFAULT_PRIOR = dict(attack='dephase', dmax=D_MAX, pmax=P_MAX, flo=F_LO, fhi=F_HI)

def sample_bloch(rng, cls, n, prior=DEFAULT_PRIOR):
    """Bloch (x, z) of the received qubit for n independent link instances of class cls (0 clean, 1 attacked)."""
    d, p = rng.uniform(0, prior['dmax'], n), rng.uniform(0, prior['pmax'], n)
    f = rng.uniform(prior['flo'], prior['fhi'], n)
    if cls == 0: return np.stack([(1 - p) * np.cos(d), (1 - p) * np.sin(d)], 1)
    if prior['attack'] == 'rotate': return np.stack([(1 - p) * np.cos(d + f), (1 - p) * np.sin(d + f)], 1)
    return np.stack([(1 - f) * (1 - p) * np.cos(d), (1 - p) * np.sin(d)], 1)

def pure_angles(rng, xz, N):
    """Per instance and per copy: RY angle of a pure state such that the average over draws equals rho=(I+xX+zZ)/2.
    rho = |r| |n><n| + (1-|r|) I/2 ; I/2 = equal mixture of |n> and |-n>.  RY(t)|0> has Bloch vector (sin t, 0, cos t)."""
    r = np.linalg.norm(xz, axis=1); t0 = np.arctan2(xz[:, 0], xz[:, 1])
    keep = rng.random((len(xz), N)) < r[:, None]
    flip = rng.random((len(xz), N)) < 0.5
    return t0[:, None] + np.where(keep, 0.0, np.where(flip, np.pi, 0.0))

def vqc_circuit(theta_L, N):
    """Prepare N qubits (parametrised RY angles), apply trained VQC, measure qubit 0 -> 1 classical bit (the decision)."""
    L = len(theta_L); a = ParameterVector('a', N); qc = QuantumCircuit(N, 1)
    for q in range(N): qc.ry(a[q], q)
    for l in range(L):
        for q in range(N): qc.ry(theta_L[l][q][0], q); qc.rz(theta_L[l][q][1], q)
        for q in range(N - 1): qc.cx(q, q + 1)
    qc.measure(0, 0); return qc, a

def classical_circuit(N):
    a = ParameterVector('a', N); qc = QuantumCircuit(N, N)
    for q in range(N): qc.ry(a[q], q)
    for q in range(N): qc.h(q)                       # measure X: outcome 0 = '+'
    qc.measure(range(N), range(N)); return qc, a

def bayes_table_X(N, prior=DEFAULT_PRIOR, G=60):
    """decide[k] = 1 (attack) if likelihood of k '+' outcomes among N copies is higher for attacked than clean (quadrature of the prior)."""
    d = (np.arange(G) + .5) * prior['dmax'] / G; p = (np.arange(G) + .5) * prior['pmax'] / G; f = (np.arange(G) + .5) * (prior['fhi'] - prior['flo']) / G + prior['flo']
    D, P = np.meshgrid(d, p, indexing='ij'); D3, P3, F3 = np.meshgrid(d, p, f, indexing='ij')
    xc = ((1 - P) * np.cos(D)).ravel()
    xa = ((1 - P3) * np.cos(D3 + F3)).ravel() if prior['attack'] == 'rotate' else ((1 - F3) * (1 - P3) * np.cos(D3)).ravel()
    L = []
    for x in (xc, xa):
        pp = (1 + x) / 2; L.append(np.array([math.comb(N, k) * np.mean(pp ** k * (1 - pp) ** (N - k)) for k in range(N + 1)]))
    return (L[1] > L[0]).astype(int)

def get_backend(mode, backend_name, N):
    if mode == 'ideal':
        from qiskit_aer import AerSimulator; return AerSimulator(), None
    if mode == 'fake':
        from qiskit_aer import AerSimulator
        from qiskit_ibm_runtime.fake_provider import FakeSherbrooke
        return AerSimulator.from_backend(FakeSherbrooke()), FakeSherbrooke()
    from qiskit_ibm_runtime import QiskitRuntimeService
    svc = QiskitRuntimeService()                                # uses credentials saved with save_account
    be = svc.backend(backend_name) if backend_name else svc.least_busy(operational=True, simulator=False, min_num_qubits=max(N, 5))
    return be, be

def run_pub(qc_t, params, shots, backend, mode):
    """Run one parametrised circuit for all parameter rows; return counts per row (list of dict bitstring->count)."""
    from qiskit_ibm_runtime import SamplerV2
    if mode in ('ideal', 'fake'):
        from qiskit_aer.primitives import SamplerV2 as AerSampler
        sampler = AerSampler.from_backend(backend)
    else:
        sampler = SamplerV2(mode=backend)                       # job mode: allowed on the Open Plan
    job = sampler.run([(qc_t, params)], shots=shots)
    if mode == 'ibm': print('  job id:', job.job_id(), flush=True)
    res = job.result()[0]; cr = list(res.data.keys())[0]; ba = getattr(res.data, cr)
    return [ba[i].get_counts() for i in range(len(params))]

def bootstrap_ci(x, y, B=2000, rng=None):
    rng = rng or np.random.default_rng(0); e = []
    for _ in range(B):
        e.append(0.5 * (rng.choice(x, len(x)).mean() + rng.choice(y, len(y)).mean()))
    return np.percentile(e, [2.5, 97.5])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['ideal', 'fake', 'ibm'], default='ideal')
    ap.add_argument('--key', default='N2_L2', help='entry of trained_params.json (N2_L2, N3_L4, H3_L6, H4_L8)')
    ap.add_argument('--circuits', type=int, default=1000, help='random link instances per class (K)')
    ap.add_argument('--shots', type=int, default=10, help='shots per instance (S)')
    ap.add_argument('--backend', default=None, help='IBM backend name, e.g. ibm_brisbane; default = least busy')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(HERE, 'trained_params.json')))[a.key]; N, theta = cfg['N'], cfg['theta']
    prior = cfg.get('prior', DEFAULT_PRIOR); rng = np.random.default_rng(a.seed); backend, _ = get_backend(a.mode, a.backend, N)
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend, seed_transpiler=a.seed)
    if a.mode == 'ibm': print('backend:', backend.name, '| qubits:', backend.num_qubits)
    table = bayes_table_X(N, prior); res = {}
    angles = {c: pure_angles(rng, sample_bloch(rng, c, a.circuits, prior), N) for c in (0, 1)}
    for name, (qc, pv) in (('vqc', vqc_circuit(theta, N)), ('classical', classical_circuit(N))):
        qc_t = pm.run(qc); err = {}
        if a.mode == 'ibm': print(f'{name}: transpiled depth {qc_t.depth()}, 2q gates {qc_t.count_ops().get("cx", 0) + qc_t.count_ops().get("ecr", 0) + qc_t.count_ops().get("cz", 0)}')
        for c in (0, 1):
            t0 = time.time(); counts = run_pub(qc_t, angles[c], a.shots, backend, a.mode)
            wrong = []
            for cnt in counts:
                tot = sum(cnt.values()); bad = 0
                for bits, n_ in cnt.items():
                    if name == 'vqc': dec = int(bits)
                    else: dec = int(table[bits.count('0')])          # '0' = '+' outcome in X basis
                    bad += n_ * (dec != c)
                wrong.append(bad / tot)
            err[c] = np.array(wrong); print(f'  {name} class {c}: error {err[c].mean():.4f} ({time.time()-t0:.0f}s)', flush=True)
        e = 0.5 * (err[0].mean() + err[1].mean()); lo, hi = bootstrap_ci(err[0], err[1], rng=rng)
        res[name] = dict(error=float(e), ci95=[float(lo), float(hi)]); print(f'{name}: error {e:.4f}  95% CI [{lo:.4f}, {hi:.4f}]')
    res.update(mode=a.mode, backend=getattr(backend, 'name', 'aer'), key=a.key, circuits_per_class=a.circuits, shots=a.shots,
               ideal_vqc_error=cfg['ideal_vqc_error'], classical_bound=cfg.get('classical_bound'), helstrom=cfg['helstrom'],
               adaptive_classical_exact=cfg.get('adaptive_classical_exact'), prior=prior)
    out = a.out or f'qstate_result_{a.mode}_{a.key}.json'; json.dump(res, open(out, 'w'), indent=1); print('wrote', out)

if __name__ == '__main__':
    main()
