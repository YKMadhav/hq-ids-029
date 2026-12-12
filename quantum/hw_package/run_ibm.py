"""Run the trained hybrid's quantum layer on 400 flows (200 attack, 200 benign) and save the raw measurement counts.

  python3 run_ibm.py --mode ideal                       # exact-circuit sampling on your computer (checks the pipeline)
  python3 run_ibm.py --mode noisy                       # local simulator that mimics ibm_kingston's noise (checks it again)
  python3 run_ibm.py --mode hardware --per-class 5      # FIRST real run: 10 circuits only, read the usage it prints
  python3 run_ibm.py --mode hardware --per-class 200    # full run, in chunks, stops at --budget-seconds

Nothing here uploads your data. Only circuits (4 angles each) go to IBM."""
import argparse, json, os, sys, time, numpy as np
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from hwcommon import load_inputs, build_circuit

ap = argparse.ArgumentParser()
ap.add_argument('--mode', choices=['ideal', 'noisy', 'hardware'], required=True)
ap.add_argument('--per-class', type=int, default=200, help='flows per class (5 = a 10-circuit test run)')
ap.add_argument('--shots', type=int, default=1000)
ap.add_argument('--backend', default='ibm_kingston')
ap.add_argument('--instance', default=None, help='name or CRN of your OPEN PLAN instance (required for --mode hardware)')
ap.add_argument('--chunk', type=int, default=100, help='circuits per job')
ap.add_argument('--budget-seconds', type=float, default=420.0, help='stop launching jobs once this much QPU time is used (Open Plan has 600 s per 28 days)')
ap.add_argument('--job-max-seconds', type=int, default=200, help='hard cap IBM enforces on each job')
ap.add_argument('--out', default='results'); ap.add_argument('--yes', action='store_true', help='skip the confirmation prompt')
a = ap.parse_args()
d = load_inputs(); W, ang, y = d['weights'], d['angles'], d['labels']
pos, neg = np.flatnonzero(y == 1)[:a.per_class], np.flatnonzero(y == 0)[:a.per_class]; n_ = min(len(pos), len(neg)); idx = np.ravel(np.column_stack([pos[:n_], neg[:n_]])); vals = ang[idx]   # interleaved, so any prefix of the run is class-balanced
qc = build_circuit(W); print(f'{len(idx)} circuits x {a.shots} shots, mode={a.mode}', flush=True); os.makedirs(a.out, exist_ok=True)
tag = f"{a.mode}_{a.per_class}pc"; used_total = 0.0; all_counts = []; meta = dict(mode=a.mode, shots=a.shots, per_class=a.per_class, idx=idx.tolist(), jobs=[])

def counts_of(res, n): bits = res[0].data.c; return [bits.get_counts(i) for i in range(n)]

if a.mode == 'ideal':
    from qiskit.primitives import StatevectorSampler
    res = StatevectorSampler(default_shots=a.shots, seed=0).run([(qc, vals)]).result(); all_counts = counts_of(res, len(idx))
elif a.mode == 'noisy':
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime import SamplerV2
    from qiskit_ibm_runtime.fake_provider import FakeKingston
    bk = AerSimulator.from_backend(FakeKingston()); isa = generate_preset_pass_manager(optimization_level=1, backend=bk, seed_transpiler=0).run(qc)
    print('transpiled depth', isa.depth(), 'two-qubit gates', isa.count_ops().get('cz', 0) + isa.count_ops().get('ecr', 0) + isa.count_ops().get('cx', 0), flush=True)
    res = SamplerV2(mode=bk).run([(isa, vals)], shots=a.shots).result(); all_counts = counts_of(res, len(idx))
else:
    if not a.instance: sys.exit('--instance is required: give the name (or CRN) of your OPEN PLAN instance, so a paid instance can never be picked by accident.')
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    tok = os.environ.get('IBM_QUANTUM_TOKEN')
    svc = QiskitRuntimeService(channel='ibm_quantum_platform', token=tok, instance=a.instance) if tok else QiskitRuntimeService(channel='ibm_quantum_platform', instance=a.instance)
    try: inst = svc.active_instance(); print('active instance:', inst)
    except Exception as e: inst = None; print('could not read active instance:', e)
    plan = ''
    try:
        for i in svc.instances():
            if a.instance in (i.get('name'), i.get('crn')): plan = str(i.get('plan', '')); print('plan of that instance:', plan)
    except Exception as e: print('could not list instances:', e)
    if plan and 'open' not in plan.lower(): sys.exit(f"STOP: instance plan is '{plan}', not the Open Plan. Nothing was run.")
    if not plan: print('WARNING: the plan of this instance could not be confirmed from code. Check on the IBM dashboard that it says Open Plan.')
    bk = svc.backend(a.backend); print('backend:', bk.name, bk.num_qubits, 'qubits; queue jobs:', bk.status().pending_jobs, flush=True)
    if not a.yes and input('Type YES to run on real hardware (uses your free Open Plan minutes): ') != 'YES': sys.exit('cancelled')
    isa = generate_preset_pass_manager(optimization_level=1, backend=bk).run(qc); print('transpiled depth', isa.depth(), 'ops', dict(isa.count_ops()), flush=True)
    for s in range(0, len(idx), a.chunk):
        if used_total >= a.budget_seconds: print(f'budget reached ({used_total:.1f} s), stopping before chunk starting at {s}'); break
        sam = SamplerV2(mode=bk); sam.options.default_shots = a.shots; sam.options.max_execution_time = a.job_max_seconds
        job = sam.run([(isa, vals[s:s + a.chunk])]); print('submitted', job.job_id(), flush=True); t0 = time.time(); res = job.result()
        all_counts += counts_of(res, len(vals[s:s + a.chunk]))
        u = None
        try: u = float(job.usage())
        except Exception:
            try: u = float(job.metrics()['usage']['quantum_seconds'])
            except Exception: pass
        used_total += (u if u is not None else 0.0); meta['jobs'].append(dict(job_id=job.job_id(), n=len(vals[s:s + a.chunk]), usage_s=u, wall_s=round(time.time() - t0, 1)))
        print(f'chunk done: usage={u} s, cumulative {used_total:.3f} s, wall {time.time() - t0:.0f} s', flush=True)
        json.dump(dict(meta=meta, counts=all_counts), open(f'{a.out}/{tag}.json', 'w'))
meta['n_done'] = len(all_counts); meta['backend'] = a.backend if a.mode == 'hardware' else a.mode; meta['usage_total_s'] = used_total
json.dump(dict(meta=meta, counts=all_counts), open(f'{a.out}/{tag}.json', 'w')); print('saved', f'{a.out}/{tag}.json', 'circuits:', len(all_counts))
