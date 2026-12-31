"""Sensitivity check for qadv items 3 and 4 on UNSW-NB15.

load_unsw() removes duplicate rows before the text columns are dropped, so rows with
identical model inputs survive. This reruns the zero-day and few-shot experiments after
also removing those, and writes results/qadv/dedup_{zeroday,fewshot}.csv and dedup_meta.json.
The committed item3/item4 files are not touched. Run: python -m qadv.dedup_sensitivity
"""
import json, os, tempfile
import pandas as pd
import qadv.item3_fewshot as few
import qadv.item4_zeroday as zd
from qadv.common import REPO, load_unsw

ZD_SEEDS, FS_REPS = 10, 6

def main():
    X, y, cat, num = load_unsw()
    keep = ~pd.DataFrame(X).duplicated().to_numpy()
    out = os.path.join(REPO, 'results', 'qadv')
    rows = []
    for seed in range(ZD_SEEDS):
        rows += zd.run_seed(seed, X[keep], y[keep], cat[keep])
        pd.DataFrame(rows).to_csv(os.path.join(out, 'dedup_zeroday.csv'), index=False)
    few.load_unsw = lambda: (X[keep], y[keep], cat[keep], num)
    here = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:  # item3 writes to a relative path
        os.makedirs(os.path.join(tmp, 'results', 'qadv'))
        os.chdir(tmp)
        try:
            few.main(FS_REPS)
            pd.read_csv('results/qadv/item3_fewshot.csv').to_csv(os.path.join(out, 'dedup_fewshot.csv'), index=False)
        finally:
            os.chdir(here)
    with open(os.path.join(out, 'dedup_meta.json'), 'w') as f:
        json.dump({'rows': int(len(X)), 'extra_copies': int((~keep).sum())}, f)

if __name__ == '__main__':
    main()
