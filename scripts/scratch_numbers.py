"""Numbers and tables for the cross-dataset / matched-control / hardware sections.

Called from scripts/generate_paper_numbers.py. Inputs: benchmark/results/v3_*.csv,
data/netflow_v3_reports/*.json and quantum/hw_package (hardware counts). Nothing here is typed by hand.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BR = os.path.join(REPO, "benchmark", "results")
SRC = {"NF3_UNSW": "UNSW-NB15", "NF3_TON": "ToN-IoT", "NF3_BOT": "BoT-IoT", "NF3_CIC18": "CSE-CIC-IDS2018"}


def _ci(d):
    d = np.asarray(d, float)
    se = d.std(ddof=1) / np.sqrt(len(d))
    t = stats.t.ppf(0.975, len(d) - 1)
    return d.mean(), d.mean() - t * se, d.mean() + t * se


def add(macro, write, booktabs):
    f3 = lambda x: f"{x:.3f}"
    # ---- dedup audit (v3 reports) ----
    rows, flows, dist = [], 0, 0
    lo_keep, hi_keep = 1.0, 0.0
    for key, name in SRC.items():
        r = json.load(open(os.path.join(REPO, "data", "netflow_v3_reports", key + ".json")))
        n, d = r["file_rows"], sum(r["dedup_counts"].values())
        b0, b1 = r["full_counts"]["Benign"], r["dedup_counts"]["Benign"]
        rows.append([name, f"{n:,}", f"{d:,} ({100 * d / n:.1f}\\%)", f"{r['conflicts_dropped']:,}", f"{b0:,} $\\to$ {b1:,}"])
        lo_keep, hi_keep = min(lo_keep, d / n), max(hi_keep, d / n)
        flows += n
    macro("scKeepLo", 100 * lo_keep, "{:.0f}"); macro("scKeepHi", 100 * hi_keep, "{:.0f}")
    macro("scDropLo", 100 * (1 - hi_keep), "{:.0f}"); macro("scDropHi", 100 * (1 - lo_keep), "{:.0f}")
    macro("scFlowsM", flows / 1e6, "{:.0f}")
    write("tab_scdedup.tex", booktabs(["Source", "Flows", "Distinct", "Label conflicts", "Benign flows"], rows, "lrrrr"))

    # ---- source identification from benign flows ----
    e = pd.read_csv(os.path.join(BR, "v3_e1_source_id.csv")).set_index("features")
    macro("scSrcAll", 100 * e.loc["all47", "acc"], "{:.1f}")
    macro("scSrcNoT", 100 * e.loc["without_temporal", "acc"], "{:.1f}")
    macro("scSrcTemp", 100 * e.loc["temporal_only", "acc"], "{:.1f}")

    # ---- novelty: family removed vs kept (XGBoost, zero shot) ----
    n = pd.read_csv(os.path.join(BR, "v3_novelty.csv"))
    z = n[(n.k == 0) & (n.model == "xgb")]
    per = z.groupby(["arm", "family", "target"]).auc.mean().unstack(0)
    macro("scNovRem", per["novel"].mean(), "{:.3f}"); macro("scNovKept", per["seen"].mean(), "{:.3f}")
    macro("scNovWithin", per["within_source_family_unseen"].mean(), "{:.3f}")
    macro("scNovP", stats.wilcoxon(per["novel"], per["seen"]).pvalue, "{:.2f}")
    macro("scNovBelow", int((per["novel"] < 0.5).sum()), "{:d}"); macro("scNovPairs", len(per), "{:d}")

    # ---- leave-one-source-out invariance ----
    i = pd.read_csv(os.path.join(BR, "v3_invariant.csv"))
    z0 = i[i.k == 0].groupby(["method", "seed"]).auc.mean().groupby("method").agg(["mean", "std"])
    order = [("raw", "Raw features"), ("drop5", "Drop 5 source-revealing features"), ("drop10", "Drop 10"), ("drop20", "Drop 20"),
             ("benign_norm", "Benign-referenced normalisation"), ("benign_norm+drop10", "Normalisation + drop 10"),
             ("mlp_no_adversary", "MLP, no adversary"), ("dann", "Gradient-reversal adversary (DANN)")]
    macro("scLosoRaw", z0.loc["raw", "mean"], "{:.3f}")
    macro("scLosoBest", z0.loc["benign_norm+drop10", "mean"], "{:.3f}"); macro("scLosoDann", z0.loc["dann", "mean"], "{:.3f}")
    write("tab_scloso.tex", booktabs(["Representation", "Zero-shot AUC"],
          [[lab, f"{z0.loc[m, 'mean']:.3f}\\,$\\pm$\\,{z0.loc[m, 'std']:.3f}"] for m, lab in order], "lr"))

    # ---- few labelled target flows (XGBoost) ----
    x = n[(n.arm == "novel") & (n.model == "xgb")]
    sh = x.groupby(["k", "seed", "family", "target"]).agg(auc=("auc", "mean"), fpr=("fpr", "mean")).reset_index()
    for k, nm in ((5, "Five"), (20, "Twenty"), (50, "Fifty")):
        macro(f"scShot{nm}", sh[sh.k == k].auc.mean(), "{:.3f}")
    macro("scFprLo", 100 * sh[sh.k > 0].groupby("k").fpr.mean().min(), "{:.1f}")
    macro("scFprHi", 100 * sh[sh.k > 0].groupby("k").fpr.mean().max(), "{:.1f}")
    h = n[(n.arm == "novel") & (n.k == 50)].groupby(["model", "seed", "family", "target"]).auc.mean().unstack(0).dropna()
    macro("scXgbMinusFull", (h.xgb - h.full).mean(), "{:+.3f}"); macro("scXgbMinusCls", (h.xgb - h.classical).mean(), "{:+.3f}")
    macro("scXgbWins", int(((h.xgb > h.full).groupby(["family", "target"]).mean() > 0.5).sum()), "{:d}")

    # ---- matched-control gap check (10 seeds, 16 pairs, 50+50 shots) ----
    g = pd.read_csv(os.path.join(BR, "v3_gap.csv"))
    for ep, tag in ((8, "Short"), (20, "Long")):
        pair = g[g.epochs == ep].groupby(["family", "target", "model"]).auc.mean().unstack()
        mu, lo, hi = _ci(pair["full"] - pair["classical"])
        macro(f"scPair{tag}D", mu, "{:+.4f}"); macro(f"scPair{tag}Lo", lo, "{:+.4f}"); macro(f"scPair{tag}Hi", hi, "{:+.4f}")
    macro("scGapSeeds", g.seed.nunique(), "{:d}"); macro("scGapPairs", g[["family", "target"]].drop_duplicates().shape[0], "{:d}")
    grow = []
    for ep in sorted(g.epochs.unique()):
        s = g[g.epochs == ep].groupby(["seed", "model"]).auc.mean().unstack()
        tag = {8: "Short", 20: "Long"}[ep]
        for m in ("full", "classical", "frozen", "mlp"):
            macro(f"scGap{tag}{m.capitalize()}", s[m].mean(), "{:.4f}")
        for m in ("classical", "frozen", "mlp"):
            mu, lo, hi = _ci(s["full"] - s[m])
            macro(f"scGap{tag}D{m.capitalize()}", mu, "{:+.4f}"); macro(f"scGap{tag}Lo{m.capitalize()}", lo, "{:+.4f}")
            macro(f"scGap{tag}Hi{m.capitalize()}", hi, "{:+.4f}")
        grow.append([f"{ep}"] + [f"{s[m].mean():.4f}" for m in ("full", "classical", "frozen", "mlp")] +
                    [f"{_ci(s['full'] - s[m])[0]:+.4f} [{_ci(s['full'] - s[m])[1]:+.4f}, {_ci(s['full'] - s[m])[2]:+.4f}]" for m in ("classical", "frozen", "mlp")])
    write("tab_scgap.tex", booktabs(["Epochs", "Full", "Matched cl.", "Frozen", "MLP head", "Full$-$matched", "Full$-$frozen", "Full$-$MLP"],
          grow, "lrrrrrrr"))

    # ---- hardware check ----
    from sklearn.metrics import roc_auc_score
    hw = os.path.join(REPO, "quantum", "hw_package")
    sys.path.insert(0, hw)
    from hwcommon import load_inputs, scores_from_z, z_from_counts
    _cwd = os.getcwd(); os.chdir(hw)
    try:
        d = load_inputs()
    finally:
        os.chdir(_cwd)
    rng = np.random.RandomState(0); out = {}
    for tag, fn in (("Ideal", "ideal_200pc"), ("Noisy", "noisy_200pc"), ("Hw", "hardware_200pc")):
        r = json.load(open(os.path.join(hw, "results", fn + ".json")))
        idx = np.array(r["meta"]["idx"][:len(r["counts"])]); zz = np.array([z_from_counts(c) for c in r["counts"]])
        s = scores_from_z(zz, d["head_W"], d["head_b"])
        out[tag] = (idx, zz, s)
    idx, zz, s = out["Hw"]
    y = d["labels"][idx]; ex_s = d["score_exact"][idx]
    macro("scHwN", len(idx), "{:d}"); macro("scHwAucExact", roc_auc_score(y, ex_s), "{:.4f}")
    for tag in ("Ideal", "Noisy", "Hw"):
        idx, zz, s = out[tag]
        macro(f"scHwAuc{tag}", roc_auc_score(d["labels"][idx], s), "{:.4f}")
        macro(f"scHwErr{tag}", np.abs(zz - d["z_exact"][idx]).mean(), "{:.3f}")
    idx, zz, s = out["Hw"]; bs = []
    for _ in range(2000):
        b = rng.randint(0, len(y), len(y))
        if len(np.unique(y[b])) == 2:
            bs.append(roc_auc_score(y[b], s[b]) - roc_auc_score(y[b], ex_s[b]))
    macro("scHwDiff", roc_auc_score(y, s) - roc_auc_score(y, ex_s), "{:+.4f}")
    macro("scHwLo", np.percentile(bs, 2.5), "{:+.4f}"); macro("scHwHi", np.percentile(bs, 97.5), "{:+.4f}")
    macro("scHwCorr", np.corrcoef(s, ex_s)[0, 1], "{:.4f}")
    write("tab_schw.tex", booktabs(["", "Exact simulator", "Ideal sampling", "Noisy simulator", "Hardware"],
          [["AUC", f"{roc_auc_score(y, ex_s):.4f}"] + [f"{roc_auc_score(d['labels'][out[t][0]], out[t][2]):.4f}" for t in ("Ideal", "Noisy", "Hw")],
           ["Mean error of $\\langle Z\\rangle$", "0"] + [f"{np.abs(out[t][1] - d['z_exact'][out[t][0]]).mean():.3f}" for t in ("Ideal", "Noisy", "Hw")]], "lrrrr"))
