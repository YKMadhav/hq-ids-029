#!/usr/bin/env python3
"""Re-run every experiment of the rebuilt pipeline from scratch, in dependency order.

  python3 reproduction/run_all.py --list                      show the stages, their commands and rough run times
  python3 reproduction/run_all.py                             run everything (several hours on 2 cores)
  python3 reproduction/run_all.py --group classical           one group: checks | original | classical | benchmark | quantum | hardware_local | paper
  python3 reproduction/run_all.py --only q_ablation q_control run selected stages
  python3 reproduction/run_all.py --quick                     SMOKE TEST ONLY: tiny seed counts, overwrites result files in this clone

Results are written to the same paths as the committed ones, so run this in a FRESH CLONE and do not commit until
reproduction/verify_reproduction.py has compared the new files with the committed ones (git HEAD).
Each stage's output goes to reproduction/logs/<stage>.log; reproduction/logs/summary.json records status and time.
Needs the data staged by reproduction/stage_data.py. The IBM hardware run itself is NOT part of this script.
"""
import argparse, json, os, shlex, subprocess, sys, time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.environ.get('HQIDS_DATA_ROOT') or os.path.join(REPO, 'data_external')   # full-data mode points this at datasets/derived/data_external
FULL = os.environ.get('HQIDS_MODE') == 'full'
RAW, NF2L = f'{EXT}/classical_raw', f'{EXT}/nf2_legacy'
TON = f'{RAW}/train_test_network.csv'
PY = shlex.quote(sys.executable)


def S(name, group, cwd, cmd, minutes, quick=None, note='', fresh=()):
    # fresh: tracked output files this stage RESUMES from if they exist (it skips finished seeds). They are deleted before a full run;
    # otherwise a fresh clone would skip every seed, regenerate nothing and the verifier would compare the committed file with itself.
    return dict(name=name, group=group, cwd=cwd, cmd=cmd, minutes=minutes, quick=quick, note=note, fresh=list(fresh))


def clear_outputs(s):
    gone = []
    for f in s['fresh']:
        fp = os.path.join(REPO, f)
        if os.path.exists(fp): os.remove(fp); gone.append(f)
    return gone


STAGES = [
    S('env', 'checks', '.', f'{PY} reproduction/env_report.py', 0),
    S('data_check', 'checks', '.', (f'{PY} datasets/prepare.py --check' if FULL else f'{PY} reproduction/stage_data.py --check'), 1),
    S('tests', 'checks', '.', f'{PY} -m pytest -q tests', 2),
    S('sim_check', 'checks', 'quantum', f'{PY} -I check_sim.py && {PY} -I check_sim2.py', 3, note='statevector simulator against PennyLane'),
    # ---- original pipeline (UNSW-NB15 forensic study): its own script, its own Python 3.11 venv ----
    S('o_reproduce', 'original', '.', 'PYTHON_BIN=${PYTHON_BIN:-python3.11} ./reproduce.sh', 240, note='needs Python 3.11 (PYTHON_BIN=/path/to/python3.11) and data/UNSW_NB15_*-set.csv from stage_data.py; creates .venv; see REPRODUCE.md for the qadv scripts it does not cover'),
    # ---- classical (rebuilt) ----
    S('c_pipeline', 'classical', '.', f'{PY} -I classical/run_pipeline.py {RAW} classical/results', 10),
    S('c_tune', 'classical', '.', f'{PY} -I classical/tune.py {RAW} classical/tuning', 20),
    S('c_dir_unsup', 'classical', '.', f'{PY} -I classical/directions.py {RAW} classical/directions unsup', 10),
    S('c_dir_thresh', 'classical', '.', f'{PY} -I classical/directions.py {RAW} classical/directions thresh', 5),
    S('c_dir_extra', 'classical', '.', f'{PY} -I classical/directions.py {RAW} classical/directions extra', 15),
    S('c_dir_artifact', 'classical', '.', f'{PY} -I classical/directions.py {RAW} classical/directions artifact', 10),
    S('c_dir_seeds', 'classical', '.', f'{PY} -I classical/directions.py {RAW} classical/directions seeds', 15),
    S('c_ton', 'classical', '.', f'{PY} -I classical/ton_cross.py {RAW} {TON} classical/ton', 10),
    S('c_transfer', 'classical', '.', f'{PY} -I classical/transfer_fix.py {RAW} {TON} classical/transfer', 15),
    S('c_calib', 'classical', '.', f'{PY} -I classical/calib_group.py {RAW} {TON} classical/calib', 15),
    S('c_netflow', 'classical', '.', f'{PY} -I classical/netflow_cross.py {NF2L} classical/netflow', 10),
    S('c_netflow_dir', 'classical', '.', f'{PY} -I classical/netflow_directions.py {NF2L} classical/netflow_dir all', 25),
    # ---- benchmark (rebuilt; new v2 samples and v3 samples) ----
    S('b_e1', 'benchmark', 'benchmark', f'{PY} -I run_benchmark.py e1', 5),
    S('b_e2', 'benchmark', 'benchmark', f'{PY} -I run_benchmark.py e2', 10),
    S('b_e3', 'benchmark', 'benchmark', f'{PY} -I run_benchmark.py e3', 15),
    S('b_v3_e1', 'benchmark', 'benchmark', f'{PY} -I run_novelty3.py e1', 5),
    S('b_v3_novelty', 'benchmark', 'benchmark', f'{PY} -I run_novelty3.py nov', 60, quick=f'{PY} -I run_novelty3.py nov 1'),
    S('b_v3_invariant', 'benchmark', 'benchmark', f'{PY} -I run_invariant3.py', 40),
    S('b_v3_gap', 'benchmark', 'benchmark', f'{PY} -I run_gap3.py 99 10', 45, quick=f'{PY} -I run_gap3.py 1 1'),
    # ---- quantum (rebuilt; legacy v2 samples + official UNSW) ----
    S('q_ablation', 'quantum', 'quantum', f'{PY} -I run_ablation.py {RAW} {NF2L} results/ablation_30seeds.csv 30', 30, quick=f'{PY} -I run_ablation.py {RAW} {NF2L} results/ablation_30seeds.csv 2', fresh=['quantum/results/ablation_30seeds.csv']),
    S('q_v2dup', 'quantum', '.', f'{PY} -I scripts/v2_sample_dup_check.py {NF2L} results/v2_sample_dup_check.json', 2, note='audit finding 8: residual feature-level duplicates in the legacy v2 samples'),
    S('q_featdedup', 'quantum', 'quantum', f'{PY} -I run_ablation_featdedup.py {RAW} {NF2L} results/ablation_featdedup_5seeds.csv 5', 5, note='sensitivity: feature-level dedup of NF_UNSW and NF_CIC18, 5 seeds, in-domain', fresh=['quantum/results/ablation_featdedup_5seeds.csv']),
    S('q_control', 'quantum', 'quantum', f'{PY} -I run_control.py', 30, note='needs results/ablation_30seeds.csv from q_ablation', fresh=['quantum/results/control_30seeds.csv']),
    S('q_kernel', 'quantum', 'quantum', f'{PY} -I run_kernel.py', 40, fresh=['quantum/results/kernel.csv']),
    S('q_sweep', 'quantum', 'quantum', f'{PY} -I run_sweep.py', 40, fresh=['quantum/results/sweep.csv']),
    S('q_noise', 'quantum', 'quantum', f'{PY} -I run_noise.py', 40),
    S('q_fewlabel', 'quantum', 'quantum', f'{PY} -I run_fewlabel.py', 40, fresh=['quantum/results/fewlabel.csv']),
    S('q_novel', 'quantum', 'quantum', f'{PY} -I run_novel.py results/novel_family.csv 3', 15, quick=f'{PY} -I run_novel.py results/novel_family.csv 1 2'),
    S('q_novel2', 'quantum', 'quantum', f'{PY} -I run_novel2.py results/novel_screened.csv 5', 20, quick=f'{PY} -I run_novel2.py results/novel_screened.csv 1 2'),
    S('q_stats', 'quantum', 'quantum',
      f'{PY} -I stats_ablation.py results/ablation_30seeds.csv results/ablation_stats.json && '
      f'{PY} -I stats_generic.py results/ablation_30seeds.csv,results/control_30seeds.csv results/control_stats.csv dataset auc full:classical,full:mlp,classical:bypass,mlp:bypass,xgb:mlp eval=in_domain && '
      f'{PY} -I stats_generic.py results/kernel.csv results/kernel_stats.csv dataset,dim auc quantum_kernel_svm:rbf_svm,quantum_kernel_svm:rff_control && '
      f'{PY} -I stats_generic.py results/sweep.csv results/sweep_stats.csv dataset,nq,reps auc full:classical,full:frozen && '
      f'{PY} -I stats_generic.py results/fewlabel.csv results/fewlabel_stats.csv k auc full:classical,full:xgb,classical:xgb && '
      f'{PY} -I stats_novel.py results/novel_family.csv results/novel_stats.csv && '
      f'{PY} -I stats_novel.py results/novel_screened.csv results/novel_screened_stats.csv', 3),
    # ---- hardware package, local parts only ----
    S('hw_inputs', 'hardware_local', 'quantum', f'{PY} -I make_hw_inputs.py results/hw_inputs_retrained.npz', 5, note='retrains the model whose circuit was run on IBM hardware and saves it APART from hw_package/hw_inputs.npz (the hardware counts belong to the committed file); hw_ideal_noisy uses the committed file'),
    S('hw_ideal_noisy', 'hardware_local', 'quantum/hw_package', f'{PY} run_ibm.py --mode ideal && {PY} run_ibm.py --mode noisy && {PY} analyze.py results/ideal_200pc.json results/noisy_200pc.json results/hardware_200pc.json', 10,
      note='hardware_*.json are the real IBM measurements and are never regenerated here'),
    # ---- paper ----
    S('p_numbers', 'paper', '.', f'{PY} scripts/generate_paper_numbers.py', 3),
    S('p_pdf', 'paper', 'paper', 'latexmk -pdf -interaction=nonstopmode paper.tex', 2, note='needs a TeX installation'),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--list', action='store_true'); ap.add_argument('--quick', action='store_true')
    ap.add_argument('--from', dest='start', help='start at this stage and run everything after it (use after an interruption; earlier results are kept)')
    ap.add_argument('--resume', action='store_true', help='keep existing output files of the resumable quantum stages (they then skip finished seeds; NOT a from-scratch run)')
    ap.add_argument('--group', nargs='+'); ap.add_argument('--only', nargs='+'); ap.add_argument('--skip', nargs='+', default=[])
    a = ap.parse_args()
    sel = [s for s in STAGES if (not a.group or s['group'] in a.group) and (not a.only or s['name'] in a.only) and s['name'] not in a.skip]
    if a.start:
        names = [s['name'] for s in sel]
        if a.start not in names: sys.exit(f'--from {a.start}: not among the selected stages {names}')
        sel = sel[names.index(a.start):]
    if a.list:
        tot = 0
        for s in sel:
            print(f"{s['name']:16s} {s['group']:15s} ~{s['minutes']:>3d} min  (cwd {s['cwd']})\n    {s['cmd'][:230]}" + (f"\n    note: {s['note']}" if s['note'] else '')); tot += s['minutes']
        print(f'\n{len(sel)} stages, roughly {tot} minutes on a 2-core machine (estimates from the original runs)'); return
    logd = os.path.join(REPO, 'reproduction', 'logs'); os.makedirs(logd, exist_ok=True)
    env = dict(os.environ, PYTHONHASHSEED='0', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', HQIDS_DATA_ROOT=EXT, HQIDS_CLASSICAL_RAW=RAW, HQIDS_NF2_LEGACY=NF2L, HQIDS_NF2=f'{EXT}/nf2', HQIDS_NF3=f'{EXT}/nf3'); summ = []
    for s in sel:
        cmd = s['quick'] if (a.quick and s['quick']) else s['cmd']
        t0 = time.time(); print(f"[{time.strftime('%H:%M:%S')}] {s['name']} ...", flush=True)
        if not a.resume:
            gone = clear_outputs(s)
            if gone: print('    removed before running (stage resumes from existing output):', ', '.join(gone), flush=True)
        senv = dict(env)
        if s['group'] in ('benchmark', 'quantum', 'hardware_local'):   # torch + xgboost in one process: single-threaded, to avoid the macOS duplicate-OpenMP deadlock (0% CPU hang)
            senv.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1', KMP_DUPLICATE_LIB_OK='TRUE')
        with open(os.path.join(logd, s['name'] + '.log'), 'w') as lg:
            rc = subprocess.call(['bash', '-c', cmd], cwd=os.path.join(REPO, s['cwd']), stdout=lg, stderr=subprocess.STDOUT, env=senv)
        row = dict(stage=s['name'], rc=rc, seconds=round(time.time() - t0), mode='quick' if a.quick else 'full'); summ.append(row)
        print(f"    {'OK' if rc == 0 else 'FAILED rc=%d (see reproduction/logs/%s.log)' % (rc, s['name'])}  {row['seconds']} s", flush=True)
        json.dump(summ, open(os.path.join(logd, 'summary.json'), 'w'), indent=1)
    bad = [r['stage'] for r in summ if r['rc']]
    print('\nfailed stages:', bad or 'none'); sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
