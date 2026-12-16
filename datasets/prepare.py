#!/usr/bin/env python3
"""Build every derived input of the study from the FULL raw dataset files in datasets/raw/.

  python3 datasets/prepare.py                      find + verify the raw files, sample the NetFlow files, build the layout the experiments read
  python3 datasets/prepare.py --check              verify only (raw files, derived layout); changes nothing
  python3 datasets/prepare.py --seed 7             re-draw the NetFlow samples with another seed (robustness check; numbers will differ from the paper)
  python3 datasets/prepare.py --cap-scale 5        5x larger per-label caps and realistic pool (lifts the 27 MB size limit)

Output: datasets/derived/data_external/ with the same layout as the frozen paper inputs (classical_raw/, nf2/, nf2_legacy/, nf3/),
plus datasets/derived/FULL_MODE_INFO.json (what was found, hashes, row counts, whether each sample equals the one used in the paper).
Nothing here edits raw files. Run from anywhere; paths are relative to the repository.

What "full data" means here (read datasets/README.md): the raw files are read in full (duplicates counted, removed and reported); the models
are then trained on a documented, seeded sample drawn from the de-duplicated full files, because the hybrid quantum simulations cap training at 20,000 flows by design.
"""
import argparse, glob, hashlib, json, os, re, shutil, subprocess, sys, time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAWD = os.path.join(REPO, 'datasets', 'raw')
DER = os.path.join(REPO, 'datasets', 'derived')
EXT = os.path.join(DER, 'data_external')
MAN = json.load(open(os.path.join(REPO, 'reproduction', 'data_manifest.json')))
PAPER_SHA = {(f['group'], f['name']): f['sha256'] for f in MAN['files']}

# group folder -> files that must exist (searched recursively, so you can drop whole downloaded folders in)
UNSW_TRAIN, UNSW_TEST = 'UNSW_NB15_training-set.csv', 'UNSW_NB15_testing-set.csv'           # the two files of the official download
UNSW_PARTS = ['UNSW_NB15_training-set_part1.csv', 'UNSW_NB15_training-set_part2.csv']       # the same training set split in two (an upload-size workaround of the project); also accepted
UNSW = UNSW_PARTS + [UNSW_TEST]                                                              # the layout the experiments read
TON = 'train_test_network.csv'
CIC17 = 'cicids2017_raw.csv'   # the paper's 56,661-row SAMPLE of CIC-IDS2017 (not the full data set); the classical stages read it from classical_raw/
NF2 = ['NF-UNSW-NB15-v2.csv', 'NF-ToN-IoT-v2.csv', 'NF-CSE-CIC-IDS2018-v2.csv']
NF3 = ['NF-UNSW-NB15-v3.csv', 'NF-ToN-IoT-v3.csv', 'NF-CICIDS2018-v3.csv', 'NF-BoT-IoT-v3.csv']
LEGACY_KEY = {'NF-UNSW-NB15-v2': 'UNSW', 'NF-ToN-IoT-v2': 'TON', 'NF-CSE-CIC-IDS2018-v2': 'CIC18'}


def sha256(path, blk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(blk), b''): h.update(b)
    return h.hexdigest()


def count_lines(path, blk=1 << 24):
    n = 0
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(blk), b''): n += b.count(b'\n')
    return n


def find(group, name):
    """Recursive, case-insensitive search for a file name under datasets/raw/<group>/."""
    hits = [p for p in glob.glob(os.path.join(RAWD, group, '**', '*'), recursive=True) if os.path.isfile(p) and os.path.basename(p).lower() == name.lower()]
    return sorted(hits)


def locate():
    need = [('ton_iot', TON), ('cic_ids2017', CIC17)] + [('netflow_v2', n) for n in NF2] + [('netflow_v3', n) for n in NF3]
    found, missing = {}, []
    t, tr, pp = find('unsw_nb15', UNSW_TEST), find('unsw_nb15', UNSW_TRAIN), [find('unsw_nb15', x) for x in UNSW_PARTS]
    if t: found[('unsw_nb15', UNSW_TEST)] = t[0]
    else: missing.append(('unsw_nb15', UNSW_TEST))
    if tr: found[('unsw_nb15', UNSW_TRAIN)] = tr[0]
    elif all(pp): found.update({('unsw_nb15', n): h[0] for n, h in zip(UNSW_PARTS, pp)})
    else: missing.append(('unsw_nb15', UNSW_TRAIN + '   (or both ' + ' and '.join(UNSW_PARTS) + ')'))
    for g, n in need:
        h = find(g, n)
        if not h: missing.append((g, n))
        else:
            found[(g, n)] = h[0]
            if len(h) > 1: print(f'  note: {n} found {len(h)} times under raw/{g}; using {os.path.relpath(h[0], REPO)}')
    return found, missing


def paper_report(name):
    for d in ('netflow_v2_reports', 'netflow_v3_reports'):
        for f in glob.glob(os.path.join(REPO, 'data', d, '*.json')):
            r = json.load(open(f))
            if r['source'] == name.replace('.csv', ''): return r
    return None


def legacy_format(sample_csv, report_json, out_csv):
    """New-format sample (IPs, ports, source, pool columns) -> the format the quantum/classical NetFlow code reads:
    the 39 feature columns + Label + Attack + sample_weight (a placeholder of 1.0; every loader drops it). IPs/ports/timestamps/source/pool are removed
    so they can never reach a model as features. Both pools (balanced + realistic) are used; they never share a row."""
    import pandas as pd
    rep = json.load(open(report_json)); feats = rep['feature_columns']
    d = pd.read_csv(sample_csv, low_memory=False)
    out = d[feats + ['Label', 'Attack']].copy(); out['sample_weight'] = 1.0
    out.to_csv(out_csv, index=False)
    return len(out), len(feats)


def check_derived():
    bad = []
    for g, names in (('classical_raw', UNSW + [TON, CIC17]),):
        for n in names:
            p = os.path.join(EXT, g, n)
            if not os.path.exists(p): bad.append(f'missing {os.path.relpath(p, REPO)}')
            elif (g, n) in PAPER_SHA and sha256(p) != PAPER_SHA[(g, n)]: bad.append(f'hash differs from the paper input: {n}')
    for g, names in (('nf2', NF2), ('nf3', NF3)):
        for n in names:
            p = os.path.join(EXT, g, n.replace('.csv', '_sample.csv'))
            if not os.path.exists(p) or os.path.getsize(p) < 1000: bad.append(f'missing/empty {os.path.relpath(p, REPO)}')
    for k in LEGACY_KEY:
        p = os.path.join(EXT, 'nf2_legacy', k + '_sample.csv')
        if not os.path.exists(p): bad.append(f'missing {os.path.relpath(p, REPO)}')
    info = os.path.join(DER, 'FULL_MODE_INFO.json')
    if not os.path.exists(info): bad.append('missing datasets/derived/FULL_MODE_INFO.json (run datasets/prepare.py)')
    if bad:
        print('FULL-DATA INPUTS NOT READY:\n  ' + '\n  '.join(bad)); return 1
    i = json.load(open(info))
    print(f"full-data inputs ready (seed {i['params']['seed']}, cap-scale {i['params']['cap_scale']}, prepared {i['prepared']})")
    for k, v in i['netflow_samples'].items(): print(f"  {k:28s} {v['rows']:>9,} rows   identical to the paper's sample: {v['identical_to_paper_sample']}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--check', action='store_true'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cap-scale', type=float, default=1.0); ap.add_argument('--force', action='store_true', help='redo the sampling even if the outputs exist')
    ap.add_argument('--skip-line-count', action='store_true', help='skip the row count of the big NetFlow files (saves a few minutes)')
    ap.add_argument('--allow-hash-mismatch', action='store_true', help='continue when a UNSW/TON file differs from the file used in the paper (results are then NOT comparable)')
    a = ap.parse_args()
    if a.check: sys.exit(check_derived())

    print('1. locating raw files under datasets/raw/ ...')
    found, missing = locate()
    for (g, n), p in found.items(): print(f'   found   {g}/{n}  ({os.path.getsize(p) / 1e9:.2f} GB)')
    if missing:
        print('\nMISSING raw files (put them anywhere below the named folder; BagIt folders can be dropped in whole):')
        for g, n in missing: print(f'   datasets/raw/{g}/   {n}')
        print('See datasets/README.md for where each file comes from.'); sys.exit(2)

    print('\n2. verifying the UNSW-NB15 and ton_iot files against the hashes of the files used in the paper ...')
    info = dict(prepared=time.strftime('%Y-%m-%d %H:%M:%S'), params=dict(seed=a.seed, cap_scale=a.cap_scale), raw={}, netflow_samples={})
    bad = 0
    cr = os.path.join(EXT, 'classical_raw'); os.makedirs(cr, exist_ok=True)
    os.environ['HQIDS_DATA_ROOT'] = EXT; sys.path.insert(0, os.path.join(REPO, 'reproduction')); import stage_data
    single = ('unsw_nb15', UNSW_TRAIN) in found
    for n, (ok, note) in stage_data.canonicalise_unsw(found[('unsw_nb15', UNSW_TRAIN)] if single else None, found[('unsw_nb15', UNSW_TEST)], cr).items():
        print(f"   {'ok       ' if ok else 'DIFFERENT'} {n}: {note}"); info['raw'][n] = dict(same_as_paper=ok, note=note); bad += (not ok)
    for g, n in ([] if single else [('unsw_nb15', x) for x in UNSW_PARTS]) + [('ton_iot', TON), ('cic_ids2017', CIC17)]:
        key = ('classical_raw', n); h = sha256(found[(g, n)]); ok = (h == PAPER_SHA[key])
        print(f"   {'ok       ' if ok else 'DIFFERENT'} {n}  {h[:16]}"); info['raw'][n] = dict(sha256=h, same_as_paper=ok); bad += (not ok)
    if bad and not a.allow_hash_mismatch:
        print('\nA UNSW-NB15 / ton_iot / CIC-IDS2017-sample file differs from the one used in the paper. These are published files, so this usually means another release or a re-saved copy.\n'
              'Fix the file, or re-run with --allow-hash-mismatch if you accept that the results will not be comparable.'); sys.exit(3)

    if not a.skip_line_count:
        print('\n3. counting rows of the NetFlow files and comparing with the files the paper sampled ...')
        for g, names in (('netflow_v2', NF2), ('netflow_v3', NF3)):
            for n in names:
                rows = count_lines(found[(g, n)]) - 1; rep = paper_report(n); exp = rep['file_rows'] if rep else None
                tag = 'same row count as the paper' if exp == rows else (f'DIFFERENT: paper sampled {exp:,}' if exp else 'no paper report')
                print(f'   {n:28s} {rows:>11,} rows   {tag}'); info['raw'][n] = dict(rows=rows, paper_rows=exp, same_rows=(exp == rows))

    print('\n4. sampling the NetFlow files (de-duplicate first, then draw) ...')
    sampler = os.path.join(REPO, 'data_prep', 'make_v3_samples.py')
    for g, folder, tag in (('netflow_v2', 'nf2', 'v2'), ('netflow_v3', 'nf3', 'v3')):
        out = os.path.join(EXT, folder); os.makedirs(out, exist_ok=True)
        want = [os.path.join(out, n.replace('.csv', '_sample.csv')) for n in (NF2 if tag == 'v2' else NF3)]
        if all(os.path.exists(w) for w in want) and not a.force and os.path.exists(os.path.join(DER, 'FULL_MODE_INFO.json')):
            prev = json.load(open(os.path.join(DER, 'FULL_MODE_INFO.json')))['params']
            if prev == info['params']: print(f'   {folder}: already sampled with these parameters (use --force to redo)'); continue
        cmd = [sys.executable, sampler, '--root', os.path.join(RAWD, g), '--out-dir', out, '--only', f'{tag}.csv', '--seed', str(a.seed), '--cap-scale', str(a.cap_scale)]
        print('   $', ' '.join(os.path.relpath(c, REPO) if c.startswith(REPO) else c for c in cmd), flush=True)
        if subprocess.call(cmd) != 0: sys.exit(f'sampler failed for {g}')

    print('\n5. building the layout the experiments read ...')
    for g, n in ([('unsw_nb15', x) for x in UNSW_PARTS] if ('unsw_nb15', UNSW_TRAIN) not in found else []) + [('ton_iot', TON), ('cic_ids2017', CIC17)]:
        dst = os.path.join(cr, n)
        if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(found[(g, n)]): shutil.copyfile(found[(g, n)], dst)
    ll = os.path.join(EXT, 'nf2_legacy'); os.makedirs(ll, exist_ok=True)
    for n in NF2:
        base = n.replace('.csv', ''); s = os.path.join(EXT, 'nf2', base + '_sample.csv')
        rows, nf = legacy_format(s, s.replace('.csv', '_report.json'), os.path.join(ll, base + '_sample.csv'))
        print(f'   nf2_legacy/{base}_sample.csv  {rows:,} rows, {nf} feature columns (IPs, ports, source, pool removed)')
    # data/UNSW_NB15_*.csv for the original pipeline (part 1 + part 2 without the second header line) - same hashes as the paper's
    if stage_data.derive_old_pipeline(): sys.exit('could not build data/UNSW_NB15_*-set.csv with the expected hashes (see above)')

    print('\n6. comparing the new NetFlow samples with the samples used in the paper ...')
    for g, folder, names in (('nf2', 'nf2', NF2), ('nf3', 'nf3', NF3)):
        for n in names:
            sn = n.replace('.csv', '_sample.csv'); p = os.path.join(EXT, folder, sn); h = sha256(p); same = (h == PAPER_SHA.get((g, sn)))
            rows = count_lines(p) - 1; info['netflow_samples'][sn] = dict(rows=rows, sha256=h, identical_to_paper_sample=same)
            print(f"   {sn:36s} {rows:>8,} rows   identical to the paper's sample: {same}")
    json.dump(info, open(os.path.join(DER, 'FULL_MODE_INFO.json'), 'w'), indent=1)
    print('\nDone. Next: python3 run_everything.py   (or python3 reproduction/run_all.py with HQIDS_MODE=full)')
    sys.exit(check_derived())


if __name__ == '__main__':
    main()
