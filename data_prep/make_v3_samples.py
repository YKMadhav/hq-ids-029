"""Sample the NetFlow v2 or v3 files (UNSW-NB15, CSE-CIC-IDS2018, ToN-IoT, BoT-IoT) to <= ~27 MB each.
Run inside the folder that contains the extracted bags:   python3 make_v3_samples.py
Needs: pandas, numpy.   RAM: roughly 1 GB for a 27M-row file.   Reads each big file twice.
What it does per file:
  pass 1  hash the feature columns of every row (IPs, ports, timestamps excluded) -> exact duplicates and rows whose
          identical features carry different labels are removed; counts per Attack are recorded BEFORE and AFTER dedup.
  select  a uniform 'realistic' pool (natural class mix, drawn first), then per Attack label up to CAP_ATTACK rows (CAP_BENIGN for Benign)
          from the remaining rows as the 'balanced' pool; the two pools never share a row.  Caps shrink automatically so the file stays under the size limit.
  pass 2  write the chosen rows with extra columns: source, pool ('balanced' / 'realistic').
IPs, ports and raw timestamps are KEPT in the output (for grouped splits and timeline work) but are not features: do not feed them to models.
Also writes <name>_sample_report.json (full-file counts, dedup counts, what was kept) and prints the header, which I need."""
import sys, os, glob, json, re, argparse, numpy as np, pandas as pd
CAP_BENIGN, CAP_ATTACK, N_REAL, MAX_MB, CHUNK, SEED = 30000, 6000, 20000, 27.0, 1_000_000, 0
def cols_of(path): return list(pd.read_csv(path, nrows=0).columns)
def classify(cols):
    low = {c: c.lower() for c in cols}
    lab = [c for c in cols if low[c] == 'label']; att = [c for c in cols if low[c] == 'attack']
    if not lab or not att: sys.exit(f'Cannot find Label/Attack columns in: {cols}')
    meta = [c for c in cols if re.search(r'^ipv4_(src|dst)_addr$|^l4_(src|dst)_port$|start_milli|end_milli|start_sec|end_sec|timestamp', low[c])]
    feat = [c for c in cols if c not in meta + lab + att]
    return lab[0], att[0], meta, feat
OUT_DIR = None   # None = write next to the source file (original behaviour)
def process(path):
    cols = cols_of(path); LAB, ATT, META, FEAT = classify(cols); src = os.path.basename(path).replace('.csv', '')
    print(f'\n== {src}\n   header ({len(cols)}): {cols}\n   features used for dedup ({len(FEAT)}); kept as meta: {META}', flush=True)
    hf, hl, codes, cmap = [], [], [], {}; n = 0
    for ch in pd.read_csv(path, chunksize=CHUNK, usecols=FEAT + [LAB, ATT], low_memory=False):
        hf.append(pd.util.hash_pandas_object(ch[FEAT], index=False).values.astype(np.uint64))
        hl.append(pd.util.hash_pandas_object(ch[[LAB, ATT]].astype(str), index=False).values.astype(np.uint64)); codes.append(ch[ATT].astype(str).map(lambda v: cmap.setdefault(v, len(cmap))).values.astype(np.int16)); n += len(ch)
        print(f'   pass 1: {n:,} rows', end='\r', flush=True)
    hf = np.concatenate(hf); hl = np.concatenate(hl); codes = np.concatenate(codes); names = list(cmap); print()
    cnt = lambda ix: {names[i]: int(c) for i, c in enumerate(np.bincount(codes[ix], minlength=len(names))) if c}
    full_counts = cnt(slice(None))
    order = np.argsort(hf, kind='stable'); hs = hf[order]; ls = hl[order]
    new_grp = np.r_[True, hs[1:] != hs[:-1]]; gid = np.cumsum(new_grp) - 1
    first_in_grp = np.zeros(n, bool); first_in_grp[order[new_grp]] = True                       # first occurrence of each feature vector
    gmin = np.minimum.reduceat(ls, np.flatnonzero(new_grp)); gmax = np.maximum.reduceat(ls, np.flatnonzero(new_grp))
    conflict = np.zeros(n, bool); conflict[order] = (gmin != gmax)[gid]                         # same features, different label
    keep = first_in_grp & ~conflict; del hs, ls, gid, order
    dedup_counts = cnt(keep); print('   after dedup:', dedup_counts, ' conflicts dropped:', int(conflict.sum()))
    rs = np.random.RandomState(SEED); idx_all = np.flatnonzero(keep)
    def draw(scale):
        real = rs.choice(idx_all, min(int(N_REAL * scale), len(idx_all)), replace=False)     # natural class mix, drawn FIRST
        rest = np.setdiff1d(idx_all, real); sel = []
        for a in dedup_counts:
            ia = rest[codes[rest] == cmap[a]]; cap = int((CAP_BENIGN if a == 'Benign' else CAP_ATTACK) * scale); sel.append(rs.choice(ia, min(cap, len(ia)), replace=False))
        return np.concatenate(sel), real
    probe = pd.read_csv(path, nrows=3000, low_memory=False); bpr = len(probe.to_csv(index=False).encode()) / len(probe) + 18
    scale = 1.0
    while True:
        bal, real = draw(scale); est = (len(bal) + len(real)) * bpr / 1e6
        if est <= MAX_MB or scale < .05: break
        scale *= MAX_MB / est * .97; rs = np.random.RandomState(SEED)
    pool = np.zeros(n, np.int8); pool[bal] = 1; pool[real] = 2
    out = path.replace('.csv', '_sample.csv') if OUT_DIR is None else os.path.join(OUT_DIR, os.path.basename(path).replace('.csv', '_sample.csv')); first = True; done = 0
    for ch in pd.read_csv(path, chunksize=CHUNK, low_memory=False):
        p = pool[done:done + len(ch)]; sub = ch[p > 0].copy(); sub.insert(0, 'pool', np.where(p[p > 0] == 1, 'balanced', 'realistic')); sub.insert(0, 'source', src)
        sub.to_csv(out, mode='w' if first else 'a', header=first, index=False); first = False; done += len(ch); print(f'   pass 2: {done:,} rows', end='\r', flush=True)
    mb = os.path.getsize(out) / 1e6; print(f'\n   wrote {out}: {len(bal) + len(real):,} rows, {mb:.1f} MB (scale {scale:.2f})')
    rep = dict(source=src, file_rows=int(n), full_counts={k: int(v) for k, v in full_counts.items()}, dedup_counts={k: int(v) for k, v in dedup_counts.items()}, conflicts_dropped=int(conflict.sum()),
               balanced_rows=int(len(bal)), realistic_rows=int(len(real)), scale=float(scale), size_mb=float(mb), header=cols, meta_columns=META, feature_columns=FEAT,
               kept_balanced=cnt(bal), kept_realistic=cnt(real))
    json.dump(rep, open(out.replace('.csv', '_report.json'), 'w'), indent=1)
if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Sample the NetFlow v2/v3 files. Defaults reproduce the samples used in the paper (seed 0, <= 27 MB each).')
    ap.add_argument('--root', default='.', help='folder searched recursively for NF-*-v2*.csv / NF-*-v3*.csv (default: current folder)')
    ap.add_argument('--out-dir', help='write the samples and reports here instead of next to each source file')
    ap.add_argument('--only', nargs='+', help='only files whose name contains one of these strings, e.g. v2 or ToN-IoT-v3')
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--cap-scale', type=float, default=1.0, help='multiply the per-label caps and the realistic pool (default 1). Anything other than 1 also lifts the size limit unless --max-mb is given.')
    ap.add_argument('--max-mb', type=float, help='size limit per sample file (default 27, or unlimited when --cap-scale is not 1)')
    a = ap.parse_args()
    SEED = a.seed; CAP_BENIGN = int(CAP_BENIGN * a.cap_scale); CAP_ATTACK = int(CAP_ATTACK * a.cap_scale); N_REAL = int(N_REAL * a.cap_scale)
    MAX_MB = a.max_mb if a.max_mb else (MAX_MB if a.cap_scale == 1.0 else 1e9)
    OUT_DIR = a.out_dir
    if OUT_DIR: os.makedirs(OUT_DIR, exist_ok=True)
    files = [f for f in glob.glob(os.path.join(a.root, '**', 'NF-*-v[23]*.csv'), recursive=True) if not f.endswith('_sample.csv')]
    if a.only: files = [f for f in files if any(k in os.path.basename(f) for k in a.only)]
    if not files: sys.exit(f"No NF-*-v2*.csv or NF-*-v3*.csv found under {a.root}")
    for f in sorted(files): process(f)
