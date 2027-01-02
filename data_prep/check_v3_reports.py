#!/usr/bin/env python3
"""Compare freshly made NetFlow v3 reports and samples with the ones the paper used.

Step 1: python3 data_prep/make_v3_samples.py --root <raw v3 folder> --out-dir <new folder> --only v3.csv
Step 2: python3 data_prep/check_v3_reports.py --new <new folder> --raw <raw v3 folder>

It changes nothing in the repository. The result is printed and written to <new folder>/CHECK.txt.
With --raw it also reads each raw file once more and lists columns whose type differs between
chunks: the sampler hashes values by type, so such a column could hide duplicates."""
import argparse, glob, hashlib, json, os, re
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = {'UNSW': 'NF-UNSW-NB15-v3', 'TON': 'NF-ToN-IoT-v3', 'BOT': 'NF-BoT-IoT-v3', 'CIC18': 'NF-CICIDS2018-v3'}
FIELDS = ['file_rows', 'full_counts', 'dedup_counts', 'conflicts_dropped', 'balanced_rows',
          'realistic_rows', 'kept_balanced', 'kept_realistic', 'feature_columns']

def paper_sha(source):
    text = open(os.path.join(REPO, 'datasets', 'SAMPLES.md'), encoding='utf-8').read()
    for line in text.splitlines():
        if f'{source}_sample.csv' in line:
            m = re.search(r'\b[0-9a-f]{64}\b', line)
            if m:
                return m.group(0)

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--new', required=True, help='folder given to the sampler as --out-dir')
    ap.add_argument('--raw', help='folder with the raw v3 files (optional type check)')
    a = ap.parse_args()
    out, bad = [], 0
    def say(s):
        print(s, flush=True); out.append(s)
    for short, source in NAMES.items():
        say(f'== {source}')
        new = os.path.join(a.new, f'{source}_sample_report.json')
        if not os.path.exists(new):
            say('   NOT CHECKED: no new report (was the raw file found under this exact name?)'); bad += 1; continue
        n = json.load(open(new))
        p = json.load(open(os.path.join(REPO, 'data', 'netflow_v3_reports', f'NF3_{short}.json')))
        for k in FIELDS:
            same = n.get(k) == p.get(k)
            bad += not same
            say(f'   {k:18s} ' + ('same' if same else f'DIFFERENT\n      paper: {p.get(k)}\n      yours: {n.get(k)}'))
        sample, want = os.path.join(a.new, f'{source}_sample.csv'), paper_sha(source)
        if want and os.path.exists(sample):
            same = sha256(sample) == want
            bad += not same
            say(f'   {"sample SHA-256":18s} ' + ('same' if same else 'DIFFERENT'))
        else:
            say(f'   {"sample SHA-256":18s} NOT CHECKED'); bad += 1
    if a.raw:
        say('== column types across chunks')
        for f in sorted(glob.glob(os.path.join(a.raw, '**', 'NF-*-v3.csv'), recursive=True)):
            kinds = {}
            for ch in pd.read_csv(f, chunksize=1_000_000, low_memory=False):
                for c, t in ch.dtypes.items():
                    kinds.setdefault(c, set()).add(str(t))
            mixed = {c: sorted(t) for c, t in kinds.items() if len(t) > 1}
            say(f'   {os.path.basename(f)}: ' + (f'MIXED {mixed}' if mixed else 'all columns keep one type'))
    say(f'RESULT: {"ALL SAME" if not bad else f"{bad} item(s) differ or were not checked"}')
    open(os.path.join(a.new, 'CHECK.txt'), 'w').write('\n'.join(out) + '\n')

if __name__ == '__main__':
    main()
