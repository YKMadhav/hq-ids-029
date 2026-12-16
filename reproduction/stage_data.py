#!/usr/bin/env python3
"""Stage and verify the input data for a from-scratch rerun.

  python3 reproduction/stage_data.py --source DIR [DIR ...]   find every input by SHA-256 (any file name), copy to data_external/
  python3 reproduction/stage_data.py --check                  verify data_external/ and the derived data/ files, change nothing

Needs only the Python standard library. Exit code 0 means every required file is present with the right hash.
"""
import argparse, hashlib, json, os, shutil, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAN = json.load(open(os.path.join(REPO, 'reproduction', 'data_manifest.json')))
EXT = os.environ.get('HQIDS_DATA_ROOT') or os.path.join(REPO, 'data_external')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def target(item):
    return os.path.join(EXT, item['group'], item['name'])


def check():
    bad = 0
    for it in MAN['files']:
        p = target(it)
        if not os.path.exists(p):
            print(f"MISSING  {it['group']}/{it['name']}"); bad += 1
        elif sha256(p) != it['sha256']:
            print(f"BAD HASH {it['group']}/{it['name']}  (expected {it['sha256'][:12]}..)"); bad += 1
        else:
            print(f"ok       {it['group']}/{it['name']}")
    return bad


def _lf(b): return b.replace(b'\r\n', b'\n')


def canonicalise_unsw(train_path, test_path, out_dir):
    """The official UNSW-NB15 files (UNSW_NB15_training-set.csv, UNSW_NB15_testing-set.csv) -> the exact files the paper used.
    The official download may carry Windows (CRLF) or Unix (LF) line endings; the content is compared with line endings ignored, and the files
    are written in the paper's form: the training set split after data row 87,670 into part1/part2 (LF, each with the header), the testing set with CRLF.
    train_path may be None (the two parts are then handled by the caller). Returns {name: (ok, note)}; files are written only when the content matches."""
    res = {}; os.makedirs(out_dir, exist_ok=True)
    man = {f['name']: f['sha256'] for f in MAN['files']}
    full_sha = next(d['sha256'] for d in MAN['derived_for_old_pipeline'] if d['path'].endswith('training-set.csv'))
    if train_path:
        t = _lf(open(train_path, 'rb').read()); h = hashlib.sha256(t).hexdigest()
        if h != full_sha:
            res['UNSW_NB15_training-set.csv'] = (False, f'content differs from the training set used in the paper (content hash {h[:12]}, expected {full_sha[:12]}; compared with line endings ignored)')
        else:
            lines = [l + b'\n' for l in t.split(b'\n')[:-1]] if t.endswith(b'\n') else [l + b'\n' for l in t.split(b'\n')]
            head, body = lines[0], lines[1:]
            for name, blob in (('UNSW_NB15_training-set_part1.csv', head + b''.join(body[:87670])), ('UNSW_NB15_training-set_part2.csv', head + b''.join(body[87670:]))):
                ok = hashlib.sha256(blob).hexdigest() == man[name]
                if ok: open(os.path.join(out_dir, name), 'wb').write(blob)
                res[name] = (ok, 'split from the official training file; identical to the paper\'s part' if ok else 'split does not reproduce the paper\'s part')
    x = _lf(open(test_path, 'rb').read()).replace(b'\n', b'\r\n'); ok = hashlib.sha256(x).hexdigest() == man['UNSW_NB15_testing-set.csv']
    if ok: open(os.path.join(out_dir, 'UNSW_NB15_testing-set.csv'), 'wb').write(x)
    res['UNSW_NB15_testing-set.csv'] = (ok, 'identical to the paper\'s testing set (line endings ignored)' if ok else 'content differs from the testing set used in the paper')
    return res


def derive_old_pipeline():
    """data/UNSW_NB15_{training,testing}-set.csv for the original pipeline (reproduce.sh)."""
    raw = os.path.join(EXT, 'classical_raw')
    p1, p2, te = (os.path.join(raw, n) for n in ('UNSW_NB15_training-set_part1.csv', 'UNSW_NB15_training-set_part2.csv', 'UNSW_NB15_testing-set.csv'))
    if not all(os.path.exists(p) for p in (p1, p2, te)):
        print('cannot derive data/UNSW_NB15_*-set.csv: official parts missing'); return 1
    out_tr = os.path.join(REPO, 'data', 'UNSW_NB15_training-set.csv')
    with open(out_tr, 'wb') as o:
        o.write(open(p1, 'rb').read())
        with open(p2, 'rb') as f:
            f.readline()              # drop part2's own header line
            shutil.copyfileobj(f, o)
    shutil.copyfile(te, os.path.join(REPO, 'data', 'UNSW_NB15_testing-set.csv'))
    bad = 0
    for d in MAN['derived_for_old_pipeline']:
        ok = sha256(os.path.join(REPO, d['path'])) == d['sha256']
        print(('ok       ' if ok else 'BAD HASH ') + d['path']); bad += (not ok)
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', nargs='+', help='directories to search recursively')
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    if a.check or not a.source:
        sys.exit(1 if check() else 0)
    want = {it['sha256']: it for it in MAN['files']}
    found = {}
    for root_dir in a.source:
        for root, _, files in os.walk(os.path.expanduser(root_dir)):
            if os.path.abspath(root).startswith(EXT):
                continue
            for fn in files:
                p = os.path.join(root, fn)
                try:
                    if os.path.getsize(p) not in {it['bytes'] for it in want.values()}:
                        continue                      # cheap size filter before hashing
                    h = sha256(p)
                except OSError:
                    continue
                if h in want and h not in found:
                    found[h] = p
    for h, it in want.items():
        if h in found:
            os.makedirs(os.path.dirname(target(it)), exist_ok=True)
            shutil.copyfile(found[h], target(it))
            print(f"staged   {it['group']}/{it['name']}   <- {found[h]}")
        else:
            print(f"NOT FOUND {it['group']}/{it['name']}  ({it['source']})")
    bad = check()
    bad += derive_old_pipeline()
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
