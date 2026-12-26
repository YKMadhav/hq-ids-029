"""In-domain AUC edge of the full hybrid over the 12-parameter classical layer, 60 seeds.

Reads the archived 60-seed run (reproduction/replication_runs/seed_replication_60seeds.zip,
merged ablation + control tables, in-domain rows only) and writes
results/seed60_edge.csv: per dataset, mean paired difference (full minus classical),
number of seeds and number of seeds with a negative difference.
The paper's abstract and discussion read these numbers through generate_paper_numbers.py.
"""
import io, os, zipfile
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZIP = os.path.join(ROOT, "reproduction", "replication_runs", "seed_replication_60seeds.zip")
OUT = os.path.join(ROOT, "results", "seed60_edge.csv")


def main():
    z = zipfile.ZipFile(ZIP)
    ab = pd.read_csv(io.BytesIO(z.read("rep/results/ablation_30seeds.csv")))
    ct = pd.read_csv(io.BytesIO(z.read("rep/results/control_30seeds.csv")))
    d = pd.concat([ab, ct], ignore_index=True)
    d = d[d["eval"] == "in_domain"]
    w = d.pivot_table(index=["dataset", "seed"], columns="model", values="auc")
    w["diff"] = w["full"] - w["classical"]
    rows = []
    for ds, g in w.groupby(level="dataset"):
        rows.append({"dataset": ds, "n_seeds": int(len(g)), "mean_diff": g["diff"].mean(),
                     "neg_seeds": int((g["diff"] < 0).sum())})
    r = pd.DataFrame(rows)
    r.to_csv(OUT, index=False, float_format="%.6f")
    print(r.to_string(index=False))


if __name__ == "__main__":
    main()
