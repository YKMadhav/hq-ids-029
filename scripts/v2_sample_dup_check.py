"""Duplicate check on the legacy NetFlow-v2 samples used by the quantum stages (audit finding 8).
Reproduces quantum/qcommon.py:19 (whole-row drop_duplicates incl. the Attack column), then counts what is left on the 39 model features,
and how many test flows of the stratified split used by the quantum stages have a feature twin in the training sample.
Usage: python3 -I scripts/v2_sample_dup_check.py data_external/nf2_legacy results/v2_sample_dup_check.json"""
import sys, glob, os, json, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
ND, OUT = sys.argv[1:3]; res = {}
def split(y, seed):   # copy of quantum/qcommon.py:22-24
    tr, rest = train_test_split(np.arange(len(y)), test_size=.3, stratify=y, random_state=seed); va, ts = train_test_split(rest, test_size=2 / 3, stratify=y[rest], random_state=seed)
    return np.random.RandomState(seed).choice(tr, min(20000, len(tr)), replace=False), va, ts
for key in ['UNSW-NB15', 'ToN-IoT', 'CSE-CIC-IDS2018']:
    f = sorted(p for p in glob.glob(f'{ND}/*') if key in os.path.basename(p) and p.endswith('-v2_sample.csv')); assert len(f) == 1, f
    d = pd.read_csv(f[0]); raw = len(d); d = d.drop(columns='sample_weight').drop_duplicates().reset_index(drop=True)
    F = [c for c in d.columns if c not in ('Label', 'Attack')]; y = d.Label.values
    twin = d.duplicated(F, keep=False); conf = d.groupby(F)['Label'].transform('nunique') > 1
    h = pd.util.hash_pandas_object(d[F], index=False).values; per_seed = []
    for seed in range(5):
        tr, va, ts = split(y, seed); trs = set(h[tr]); per_seed.append(float(np.mean([v in trs for v in h[ts]])))
    res[key] = dict(rows_after_row_dedup=int(len(d)), feature_columns=len(F), rows_sharing_feature_vector=int(twin.sum()), fraction_sharing=float(twin.mean()),
                    extra_rows_to_remove=int(d.duplicated(F).sum()), label_conflict_rows=int(conf.sum()), test_twin_in_train_fraction_mean=float(np.mean(per_seed)), test_twin_in_train_fraction_by_seed=per_seed)
    print(key, res[key])
json.dump(res, open(OUT, 'w'), indent=1)
