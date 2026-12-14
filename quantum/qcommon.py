import sys, os, glob, importlib.util, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score
_here = os.path.dirname(os.path.abspath(__file__)); _s = importlib.util.spec_from_file_location('hybrid2', f'{_here}/hybrid2.py'); H = importlib.util.module_from_spec(_s); _s.loader.exec_module(H)
torch.set_num_threads(2)
_repo = os.path.dirname(_here)
# Input locations (see REPRODUCE.md): UD = official UNSW-NB15 CSVs, ND = the three legacy NetFlow-v2 samples (with a sample_weight column).
UD = os.environ.get('HQIDS_CLASSICAL_RAW', f'{_repo}/data_external/classical_raw'); ND = os.environ.get('HQIDS_NF2_LEGACY', f'{_repo}/data_external/nf2_legacy')
def nf2_legacy_file(key):
    c = sorted(p for p in glob.glob(f'{ND}/*') if key in os.path.basename(p) and p.endswith('-v2_sample.csv'))
    assert len(c) == 1, f'expected exactly one legacy v2 sample for {key} in {ND}, found {c}'
    return c[0]
rd = lambda p: pd.read_csv(p, encoding='utf-8-sig')
def load():
    tr_ = pd.concat([rd(f) for f in sorted(glob.glob(f'{UD}/*UNSW*part*'))], ignore_index=True); te_ = rd(glob.glob(f'{UD}/*testing-set.csv')[0]); u = pd.concat([tr_, te_], ignore_index=True)
    FE = [c for c in tr_.columns if c not in ['id', 'proto', 'service', 'state', 'attack_cat', 'label']]
    u = u[~(u.groupby(FE)['label'].transform('nunique') > 1)].drop_duplicates(FE).reset_index(drop=True); D = {'UNSW_orig': (u[FE].values.astype(float), u.label.values)}
    for k, key in {'NF_UNSW': 'UNSW-NB15', 'NF_TON': 'ToN-IoT', 'NF_CIC18': 'CSE-CIC-IDS2018'}.items():
        f = nf2_legacy_file(key); d = pd.read_csv(f).drop(columns='sample_weight').drop_duplicates().reset_index(drop=True)
        D[k] = (d[[c for c in d.columns if c not in ('Label', 'Attack')]].values.astype(float), d.Label.values)
    return D, {k: np.log1p(np.abs(X)) for k, (X, y) in D.items()}
def split(y, seed):
    tr, rest = train_test_split(np.arange(len(y)), test_size=.3, stratify=y, random_state=seed); va, ts = train_test_split(rest, test_size=2 / 3, stratify=y[rest], random_state=seed)
    return np.random.RandomState(seed).choice(tr, min(20000, len(tr)), replace=False), va, ts
def train_eval(mode, Xtr, ytr, seed, evals, nq=4, reps=2, w=None, epochs=10, keep_model=False):
    torch.manual_seed(seed); m = H.Hybrid2(Xtr.shape[1], mode, seed, nq, reps); opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=3e-3)
    X, y = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr); ww = torch.ones(len(y)) if w is None else torch.tensor(w, dtype=torch.float32); g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(y), generator=g)
        for i in range(0, len(y), 256):
            b = perm[i:i + 256]
            if len(b) < 8: continue
            opt.zero_grad(); loss = (nn.functional.cross_entropy(m(X[b]), y[b], reduction='none') * ww[b]).sum() / ww[b].sum(); loss.backward(); opt.step()
    m.eval(); out = {}
    with torch.no_grad():
        for name, (Xe, ye) in evals.items():
            p = torch.softmax(m(torch.tensor(Xe, dtype=torch.float32)), 1)[:, 1].numpy(); out[name] = (roc_auc_score(ye, p), balanced_accuracy_score(ye, p > .5), accuracy_score(ye, p > .5), p)
    npar = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return (out, npar, m) if keep_model else (out, npar)
