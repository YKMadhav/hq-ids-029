"""Shrink CIC-IDS2017 'TrafficLabelling' (or MachineLearningCVE) to a few MB for upload.
Usage:  python make_cic2017_sample.py <folder_with_the_day_CSVs> [out.csv.gz]
Keeps, per day file: ALL attack flows up to 15,000 per label, plus 25,000 random benign flows.
Keeps Timestamp + Label + every numeric feature. Needs: pip install pandas
"""
import sys, glob, os
import pandas as pd

folder = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else "cic2017_sample.csv.gz"
CAP_ATTACK, N_BENIGN = 15000, 25000
parts = []
for f in sorted(glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True)):
    day = os.path.basename(f).split("-")[0]  # Monday / Tuesday / ...
    df = pd.read_csv(f, encoding="latin-1", low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]
    drop = [c for c in ("Flow ID", "Source IP", "Destination IP", "SimillarHTTP", "Unnamed: 0") if c in df.columns]
    df = df.drop(columns=drop)
    df["day"] = day; df["src_file"] = os.path.basename(f)
    is_b = df["Label"].astype(str).str.strip().str.upper() == "BENIGN"
    atk = df[~is_b].groupby("Label", group_keys=False).apply(lambda g: g.sample(min(len(g), CAP_ATTACK), random_state=0))
    ben = df[is_b].sample(min(is_b.sum(), N_BENIGN), random_state=0)
    parts.append(pd.concat([atk, ben]))
    print(f"{os.path.basename(f)}: {len(df):,} rows -> kept {len(parts[-1]):,}", flush=True)
res = pd.concat(parts, ignore_index=True)
res.to_csv(out, index=False, compression="gzip")
print(f"Wrote {out}: {len(res):,} rows, {os.path.getsize(out)/1e6:.1f} MB")
print(res.groupby(["day", "Label"]).size())
