"""Duplicate counts in the two column spaces: the full record (what deduplicate_flows hashes) and the numeric model inputs.

Usage: python3 -I scripts/dedup_space_check.py DIR_WITH_OFFICIAL_UNSW_CSVS OUT_JSON
DIR holds UNSW_NB15_training-set_part1.csv, UNSW_NB15_training-set_part2.csv and UNSW_NB15_testing-set.csv.
Writes results/dedup_space_check.json, which scripts/generate_paper_numbers.py reads.
"""
import json, sys, os
import pandas as pd

D, OUT = sys.argv[1], sys.argv[2]
IDL = ("id", "label", "attack_cat", "attack_category", "binary_label", "clean_cat")
META = ("proto", "service", "state")   # stripped before the models see a flow (src/data_loader.py, UNSW_METADATA_COLUMNS)
rd = lambda f: pd.read_csv(os.path.join(D, f), encoding="utf-8-sig")
tr = pd.concat([rd("UNSW_NB15_training-set_part1.csv"), rd("UNSW_NB15_training-set_part2.csv")], ignore_index=True)
te = rd("UNSW_NB15_testing-set.csv")
full = [c for c in tr.columns if c not in IDL]; num = [c for c in full if c not in META]
h = lambda d, c: pd.util.hash_pandas_object(d[c], index=False)
uniq = tr.drop_duplicates(subset=full, keep="first").reset_index(drop=True)
pool = uniq[~h(uniq, full).isin(set(h(te, full)))].reset_index(drop=True)
test = te[~h(te, full).isin(set(h(tr, full)))].reset_index(drop=True)
twins = int(h(test, num).isin(set(h(pool, num))).sum())
# Same partition built by hashing only the numeric model inputs (the stricter space the models see).
uniq_n = tr.drop_duplicates(subset=num, keep="first").reset_index(drop=True)
pool_n = uniq_n[~h(uniq_n, num).isin(set(h(te, num)))].reset_index(drop=True)
test_n = te[~h(te, num).isin(set(h(tr, num)))].reset_index(drop=True)
res = dict(full_columns=len(full), numeric_columns=len(num), pool_rows=len(pool), test_rows=len(test),
           test_rows_with_numeric_twin_in_pool=twins, test_numeric_twin_fraction=twins / len(test),
           pool_rows_numeric_space=len(pool_n), test_rows_numeric_space=len(test_n))
json.dump(res, open(OUT, "w"), indent=1); print(res)
