#!/usr/bin/env python3
"""Fast wiring check (about 1 stage x TIMEOUT seconds): start every stage of run_all.py and stop it after a time limit.

  python3 reproduction/smoke_test.py [--timeout 90] [--only NAME ...]

After each stage the tracked result directories are restored with git checkout, so a stopped stage cannot poison the next one.
A stage that is still running when the limit hits ("started") has passed imports, paths and argument parsing; a stage that exits
earlier with an error is reported with the end of its log. It does NOT check results and it restores tracked result files after every stage (git checkout), so use a git clone. The real reproduction is run_all.py.
"""
import argparse, importlib.util, os, subprocess, sys, time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location('run_all', os.path.join(REPO, 'reproduction', 'run_all.py'))
RA = importlib.util.module_from_spec(spec); spec.loader.exec_module(RA)

ap = argparse.ArgumentParser(); ap.add_argument('--timeout', type=int, default=90); ap.add_argument('--only', nargs='+')
a = ap.parse_args()
os.makedirs(os.path.join(REPO, 'reproduction', 'logs'), exist_ok=True)
env = dict(os.environ, PYTHONHASHSEED='0', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
bad = []
for s in RA.STAGES:
    if a.only and s['name'] not in a.only: continue
    log = os.path.join(REPO, 'reproduction', 'logs', f"smoke_{s['name']}.log"); t0 = time.time()
    RA.clear_outputs(s)   # resumable stages would otherwise skip every seed and finish without running anything
    with open(log, 'w') as lg:
        try:
            rc = subprocess.call(['bash', '-c', 'set -o pipefail; ' + (s['quick'] or s['cmd'])], cwd=os.path.join(REPO, s['cwd']), stdout=lg, stderr=subprocess.STDOUT, env=env, timeout=a.timeout)
            state = 'finished' if rc == 0 else f'FAILED rc={rc}'
        except subprocess.TimeoutExpired:
            state = 'started'
    if os.path.isdir(os.path.join(REPO, '.git')):   # undo partial outputs of a stage that was stopped, so later stages see the committed inputs
        subprocess.call(['git', '-C', REPO, 'checkout', '-q', '--', 'classical', 'benchmark/results', 'quantum/results', 'quantum/hw_package', 'results', 'paper'])
    print(f"{s['name']:16s} {state:14s} {time.time() - t0:5.0f}s", flush=True)
    if state.startswith('FAILED'):
        bad.append(s['name']); print('    ' + '\n    '.join(open(log).read().strip().splitlines()[-6:]))
print('\nwiring errors:', bad or 'none'); sys.exit(1 if bad else 0)
