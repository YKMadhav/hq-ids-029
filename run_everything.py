#!/usr/bin/env python3
"""ONE command that re-runs the whole study from the raw datasets and regenerates every number of the paper.
Everything except the IBM hardware measurement itself (that was a real device run and cannot be repeated offline).

  python3 run_everything.py                 preflight -> environment -> datasets/prepare.py -> every experiment -> paper numbers -> comparison -> results bundle
  python3 run_everything.py --dry-run       print the plan (checks, stages, rough times) and run nothing
  python3 run_everything.py --from q_ablation        continue after an interruption (earlier results are kept)
  python3 run_everything.py --seed 7        re-draw the NetFlow samples with another seed (robustness check)
  python3 run_everything.py --cap-scale 5   5x larger NetFlow samples (slower; lifts the 27 MB sample size limit)
  python3 run_everything.py --quick         SMOKE TEST: tiny seed counts, minutes instead of hours. The numbers it writes are meaningless.

Before you start: put the dataset files in datasets/raw/ (see datasets/README.md). This script never asks for, stores or sends any key or password.
Results overwrite the tracked result files of this clone (that is how the comparison with the paper works): do NOT commit them.
To go back to the paper's files at any time:  git checkout -- classical benchmark/results quantum/results quantum/hw_package results paper
Rough time: 14 hours on a 2-core laptop (about 10 of them for the rebuilt pipeline, about 4 for the original one). Estimates, not measurements.
"""
import argparse, glob, json, os, platform, shutil, subprocess, sys, time, zipfile

REPO = os.path.dirname(os.path.abspath(__file__))
os.chdir(REPO)
VENV = os.path.join(REPO, '.venv-full')
RESULT_DIRS = ['classical', 'benchmark/results', 'quantum/results', 'quantum/hw_package', 'results', 'paper']


def say(msg=''): print(msg, flush=True)


def sh(cmd, **kw): return subprocess.call(cmd, cwd=REPO, **kw)


def out(cmd):
    try: return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True).stdout.strip()
    except Exception: return ''


def mem_gb():
    try:
        if sys.platform == 'darwin': return int(out(['sysctl', '-n', 'hw.memsize'])) / 2**30
        for l in open('/proc/meminfo'):
            if l.startswith('MemTotal'): return int(l.split()[1]) / 2**20
    except Exception: pass
    return None


def venv_python(): return os.path.join(VENV, 'Scripts' if os.name == 'nt' else 'bin', 'python')


def preflight(a):
    say('== 1. preflight')
    v = sys.version_info; ok = True
    say(f'   python      {platform.python_version()} ({sys.executable})  on {platform.system()} {platform.machine()}')
    if not ((3, 11) <= (v.major, v.minor) <= (3, 13)):
        say('   PROBLEM: use Python 3.11, 3.12 or 3.13 for the main environment (the pinned packages are not built for other versions).'); ok = False
    free = shutil.disk_usage(REPO).free / 2**30
    raw_gb = sum(os.path.getsize(q) for q in glob.glob(os.path.join(REPO, 'datasets', 'raw', '**', '*.csv'), recursive=True)) / 2**30
    need = 5 if a.quick else 12 + max(0.0, 24 - raw_gb)    # environment ~6 GB + samples/results/logs ~6 GB, plus the raw files that are not on disk yet
    say(f'   disk free   {free:.0f} GB   (raw files already in datasets/raw: {raw_gb:.0f} of about 24 GB; {need:.0f} GB free space needed in addition)')
    if free < need: say('   PROBLEM: not enough free disk space.'); ok = False
    m = mem_gb(); say(f'   memory      {m:.0f} GB   (8 GB is enough for the sampler on the largest file; 16 GB is comfortable)' if m else '   memory      unknown')
    say(f'   git         {out(["git", "rev-parse", "--abbrev-ref", "HEAD"])} @ {out(["git", "rev-parse", "--short", "HEAD"])}')
    py311 = shutil.which('python3.11'); say(f'   python3.11  {py311 or "NOT FOUND"}   (needed only for the original forensic pipeline, stage o_reproduce)')
    tex = shutil.which('latexmk'); say(f'   latexmk     {tex or "NOT FOUND"}   (needed only for the paper PDF, stage p_pdf)')
    for g, n in (('unsw_nb15', 2), ('ton_iot', 1), ('cic_ids2017', 1), ('netflow_v2', 3), ('netflow_v3', 4)):
        d = os.path.join(REPO, 'datasets', 'raw', g)
        k = sum(1 for r, _, fs in os.walk(d) for f in fs if f.lower().endswith('.csv'))
        say(f'   raw/{g:<11s} {k} csv file(s) found, {n} needed')
    return ok, bool(py311), bool(tex)


def make_env(a):
    if a.no_venv: return sys.executable
    say('\n== 2. environment (.venv-full)')
    if not os.path.exists(venv_python()):
        if sh([sys.executable, '-m', 'venv', VENV]): sys.exit('could not create the virtual environment')
    py = venv_python(); req = os.path.join(REPO, 'reproduction', 'requirements-rebuilt.txt')
    marker = os.path.join(VENV, '.installed')
    import hashlib; want = hashlib.sha256(open(req, 'rb').read()).hexdigest()[:16]    # reinstall when the requirements file changed since the last install
    have = open(marker).read().split()[-1] if os.path.exists(marker) else ''
    if have != want or a.reinstall:
        say('   installing the pinned packages (a few minutes; torch is large) ...')
        r = sh([py, '-m', 'pip', 'install', '-q', '--upgrade', 'pip']) or sh([py, '-m', 'pip', 'install', '-q', '-r', req])
        if r and a.loose:
            say('   pinned install failed; --loose given: installing the same packages without version pins (results may differ slightly)')
            names = [l.split('==')[0].strip() for l in open(req) if l.strip() and not l.startswith('#')]
            r = sh([py, '-m', 'pip', 'install', '-q'] + names)
        if r: sys.exit('\npackage install failed. Read the error above. On Apple silicon with a very new Python, try python3.12, or re-run with --loose.')
        open(marker, 'w').write(time.strftime('%F %T') + ' ' + want)
    say(f'   using {py}'); sh([py, 'reproduction/env_report.py']); return py


def bundle(py_ok=True):
    ts = time.strftime('%Y%m%d_%H%M%S'); zn = os.path.join(REPO, f'results_bundle_{ts}.zip'); n = 0; skipped = []
    with open(os.path.join(REPO, 'reproduction', 'logs', 'git_state.txt'), 'w') as f:
        f.write(out(['git', 'rev-parse', 'HEAD']) + '\n\n' + out(['git', 'status', '--short']) + '\n\n' + out(['git', 'diff', '--stat']) + '\n')
    pats = []
    for d in RESULT_DIRS:
        for r, _, fs in os.walk(os.path.join(REPO, d)):
            if any(x in r for x in ('__pycache__', '.git', 'qadv/qstate')): continue
            for f in fs:
                if f.endswith(('.csv', '.json', '.md', '.tex', '.pdf', '.log', '.txt', '.npz', '.html')): pats.append(os.path.join(r, f))
    for r, _, fs in os.walk(os.path.join(REPO, 'reproduction', 'logs')): pats += [os.path.join(r, f) for f in fs]
    pats.append(os.path.join(REPO, 'datasets', 'derived', 'FULL_MODE_INFO.json'))
    for r, _, fs in os.walk(os.path.join(REPO, 'datasets', 'derived', 'data_external')): pats += [os.path.join(r, f) for f in fs if f.endswith('_report.json')]
    with zipfile.ZipFile(zn, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(set(pats)):
            if not os.path.exists(p): continue
            if os.path.getsize(p) > 60e6: skipped.append(os.path.relpath(p, REPO)); continue
            z.write(p, os.path.relpath(p, REPO)); n += 1
    say(f'   {n} files -> {os.path.relpath(zn, REPO)}  ({os.path.getsize(zn) / 1e6:.0f} MB)' + (f'; left out (over 60 MB): {skipped}' if skipped else ''))
    return zn


def baseline_ref(a):
    """The paper's committed result files are the baseline, not whatever HEAD holds (HEAD can contain result files someone committed after a partial run)."""
    if a.baseline: return a.baseline
    for ref in ('origin/main', 'main'):
        if subprocess.run(['git', '-C', REPO, 'rev-parse', '--verify', '-q', ref + '^{commit}'], capture_output=True).returncode == 0: return ref
    return 'HEAD'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dry-run', action='store_true'); ap.add_argument('--quick', action='store_true', help='smoke test only')
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--cap-scale', type=float, default=1.0)
    ap.add_argument('--from', dest='start'); ap.add_argument('--only', nargs='+'); ap.add_argument('--skip', nargs='+', default=[])
    ap.add_argument('--no-venv', action='store_true', help='use the current Python instead of creating .venv-full')
    ap.add_argument('--reinstall', action='store_true'); ap.add_argument('--loose', action='store_true', help='if the pinned install fails, install unpinned')
    ap.add_argument('--skip-line-count', action='store_true', help='skip the row count of the big raw files in datasets/prepare.py')
    ap.add_argument('--yes', action='store_true', help='do not ask for confirmation')
    ap.add_argument('--baseline', help='git ref the paper comparison uses (default: origin/main, else main, else HEAD). Use it when result files were committed on this branch.')
    ap.add_argument('--verify-only', action='store_true', help='run no experiments: only compare the files now in the working tree with the baseline and write the results bundle')
    a = ap.parse_args()
    if a.verify_only:
        py = venv_python() if os.path.exists(venv_python()) else sys.executable; ref = baseline_ref(a)
        say(f'== comparison with the paper (baseline {ref})'); sh([py, 'reproduction/verify_reproduction.py', '--baseline', ref], env=dict(os.environ, HQIDS_MODE='full'))
        say('\n== results bundle'); zn = bundle(); say(f'\nDONE. Send me {os.path.basename(zn)}.'); return
    ok, have311, havetex = preflight(a)
    skip = list(a.skip)
    if not have311 and 'o_reproduce' not in skip: skip.append('o_reproduce'); say('   -> stage o_reproduce (original pipeline) will be SKIPPED: python3.11 not found. Install it and run: python3 run_everything.py --only o_reproduce')
    if not havetex and 'p_pdf' not in skip: skip.append('p_pdf'); say('   -> stage p_pdf (paper PDF) will be SKIPPED: latexmk not found. All paper numbers are still generated.')
    if not ok and not a.dry_run: sys.exit('\nFix the problems above first.')
    if a.dry_run:
        say('\n== plan'); say('   2. create .venv-full and install reproduction/requirements-rebuilt.txt')
        say(f'   3. python datasets/prepare.py --seed {a.seed} --cap-scale {a.cap_scale}')
        say('   4. python reproduction/run_all.py  (HQIDS_MODE=full)'); sh([sys.executable, 'reproduction/run_all.py', '--list'] + (['--only'] + a.only if a.only else []) + (['--skip'] + skip if skip else []), env=dict(os.environ, HQIDS_MODE='full'))
        say('   5. python reproduction/verify_reproduction.py  ->  reproduction/logs/macro_comparison.csv'); say('   6. results_bundle_<time>.zip  (send this file back)'); return
    if not a.yes:
        say('\nThis overwrites the tracked result files of this clone and runs for many hours. Do not commit afterwards.')
        if input('Type YES to continue: ').strip() != 'YES': sys.exit('stopped')
    py = make_env(a)
    env = dict(os.environ, HQIDS_MODE='full', PYTHONUNBUFFERED='1')
    say('\n== 3. datasets (find, verify, sample, adapt)')
    pc = [py, 'datasets/prepare.py', '--seed', str(a.seed), '--cap-scale', str(a.cap_scale)] + (['--skip-line-count'] if a.skip_line_count else [])
    if sh(pc, env=env): sys.exit('\ndatasets/prepare.py failed (read its message above). Fix the data and run this command again.')
    env['HQIDS_DATA_ROOT'] = os.path.join(REPO, 'datasets', 'derived', 'data_external')
    say('\n== 4. experiments (every stage, in dependency order; the log of each is reproduction/logs/<stage>.log)')
    cmd = [py, 'reproduction/run_all.py'] + (['--quick'] if a.quick else []) + (['--from', a.start] if a.start else []) + (['--only'] + a.only if a.only else []) + (['--skip'] + skip if skip else [])
    if shutil.which('caffeinate') and sys.platform == 'darwin': cmd = ['caffeinate', '-i'] + cmd      # stop the Mac sleeping during a many-hour run
    t0 = time.time(); rc = sh(cmd, env=env)
    say(f'\n   experiments finished with exit code {rc} after {(time.time() - t0) / 3600:.1f} h (a non-zero code means at least one stage failed: see reproduction/logs/summary.json)')
    say('\n== 5. comparison with the paper (files, paper macros, tables)')
    ref = baseline_ref(a); say(f'   baseline for the comparison: {ref}'); sh([py, 'reproduction/verify_reproduction.py', '--baseline', ref], env=env)
    say('\n== 6. results bundle'); zn = bundle()
    say(f'\nDONE. Send me {os.path.basename(zn)}. Do not commit anything. OPTIONAL, and only after the bundle is saved (it DISCARDS this run\'s regenerated results and cannot be undone): to go back to the paper\'s files run git checkout {ref} -- {" ".join(RESULT_DIRS)}')


if __name__ == '__main__':
    main()
