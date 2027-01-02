#!/usr/bin/env python3
"""Say how two versions of a NetFlow sample differ:  python3 data_prep/diff_samples.py PAPER.csv NEW.csv
Prints counts only, no data rows."""
import sys
import numpy as np, pandas as pd

def main(a_path, b_path):
    a, b = (pd.read_csv(p, dtype=str, keep_default_na=False) for p in (a_path, b_path))
    print(f'rows: paper {len(a):,}  new {len(b):,}')
    if list(a.columns) != list(b.columns):
        print('COLUMNS DIFFER:', sorted(set(a.columns) ^ set(b.columns)) or 'same names, other order'); return
    if len(a) == len(b):
        ne = a.values != b.values
        print(f'rows that differ at the same position: {int(ne.any(1).sum()):,}')
        for j in np.flatnonzero(ne.any(0)):
            x, y = a.iloc[:, j][ne[:, j]], b.iloc[:, j][ne[:, j]]
            xn, yn = pd.to_numeric(x, errors='coerce'), pd.to_numeric(y, errors='coerce')
            same_number = int(np.isclose(xn, yn, rtol=1e-12, atol=0).sum())
            print(f'   column {a.columns[j]}: {len(x):,} cells differ, {same_number:,} of them are the same number written differently')
    ka, kb = (pd.util.hash_pandas_object(d, index=False).value_counts() for d in (a, b))
    d = ka.sub(kb, fill_value=0)
    print(f'rows only in the paper file: {int(d[d > 0].sum()):,}   only in the new file: {int(-d[d < 0].sum()):,}')
    for col in ('pool', 'Attack'):
        if col in a:
            t = pd.concat([a[col].value_counts(), b[col].value_counts()], axis=1).fillna(0)
            print(f'{col} counts:', 'same' if (t.iloc[:, 0] == t.iloc[:, 1]).all() else 'DIFFERENT')

if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
