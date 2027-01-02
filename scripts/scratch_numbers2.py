"""Extended classical study and v2 quantum-evaluation numbers/tables for paper/paper.tex.

Called from scripts/generate_paper_numbers.py (after scratch_numbers.add). Reads classical/**/*.csv|json and
quantum/results/*.csv. Nothing is typed by hand.
"""
import json
import os

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = {"dt": "Decision tree", "logreg": "Logistic regression", "knn": "$k$-NN", "gnb": "Gaussian NB", "rf": "Random forest",
        "extratrees": "Extra trees", "histgb": "Hist.\\ gradient boosting", "adaboost": "AdaBoost", "xgb": "XGBoost", "mlp": "MLP",
        "lda": "LDA", "qda": "QDA", "linear_svm_cal": "Linear SVM (calibrated)", "rbf_svm_20k": "RBF-SVM (20k)",
        "voting_soft": "Soft voting", "stacking": "Stacking", "full": "Full hybrid", "classical": "Matched classical",
        "frozen": "Frozen circuit", "bypass": "Bypassed", "mlp_": "MLP head"}
DS = {"NF_CIC18": "CSE-CIC-IDS2018 (NF)", "NF_TON": "ToN-IoT (NF)", "NF_UNSW": "UNSW-NB15 (NF)", "UNSW_orig": "UNSW-NB15 (original)"}


def R(p):
    return pd.read_csv(os.path.join(REPO, p))


def cell(m, lo, hi):
    return f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def add(macro, write, booktabs):
    pc = lambda x: f"{100 * x:.1f}"
    f3 = lambda x: f"{x:.3f}"
    # ---------------- tuning ----------------
    t = R("classical/tuning/tuned_vs_default.csv")
    pv = t.pivot_table(index="model", columns=["protocol", "setting"], values="acc")
    order = ["logreg", "dt", "knn", "gnb", "adaboost", "rf", "extratrees", "histgb", "xgb", "mlp"]
    # A is an internal hold-out drawn exclusively from official training rows;
    # B is the single final evaluation on the official test partition.
    internal = "A_train_internal"
    rows = [[NAME[m]] + [pc(pv.loc[m, (p, s)]) for p in (internal, "B_official") for s in ("default", "tuned")] for m in order]
    write("tab_xtune.tex", booktabs(["Model", "Train internal: default", "tuned", "Official: default", "tuned"], rows, "lrrrr"))
    for p, tag in ((internal, "A"), ("B_official", "B")):
        g = 100 * (pv[(p, "tuned")] - pv[(p, "default")])
        macro(f"xTuneMean{tag}", g.mean(), "{:+.2f}"); macro(f"xTuneMax{tag}", g.max(), "{:+.2f}")
    macro("xTuneModels", len(order), "{:d}")
    top = ["xgb", "histgb", "rf", "extratrees"]
    for p, tag in ((internal, "A"), ("B_official", "B")):
        gg = 100 * (pv[(p, "tuned")] - pv[(p, "default")]).loc[top]
        macro(f"xTuneTopMax{tag}", gg.abs().max(), "{:.2f}")
    # ---------------- seeds ----------------
    s = R("classical/directions/seeds.csv")
    g = s.groupby("model").agg(acc=("acc", "mean"), sd=("acc", "std"), auc=("auc", "mean")).sort_values("acc", ascending=False)
    write("tab_xseeds.tex", booktabs(["Model", "Accuracy (\\%)", "AUC"], [[NAME[m], f"{100 * r.acc:.2f}\\,$\\pm$\\,{100 * r.sd:.2f}", f3(r.auc)] for m, r in g.iterrows()], "lrr"))
    macro("xSeedN", s.seed.nunique(), "{:d}"); macro("xXgbAcc", 100 * g.loc["xgb", "acc"], "{:.2f}"); macro("xXgbSd", 100 * g.loc["xgb", "sd"], "{:.2f}")
    ev = R("classical/directions/extra.csv").set_index("model"); tv = R("classical/tuning/tuned_vs_default.csv")
    hg = tv[(tv.model == "histgb") & (tv.setting == "default") & (tv.protocol == "B_official")].acc.iloc[0]
    assert ev.loc["stacking", "accB"] > hg, "stacking wording in paper.tex no longer matches"
    macro("xStackOff", 100 * ev.loc["stacking", "accB"], "{:.2f}"); macro("xHgbOff", 100 * hg, "{:.2f}")
    xr, sv = ev.loc["xgb", "acc"], ev.loc["voting_soft", "acc"]
    assert sv > xr > ev.loc["histgb", "acc"], "soft-voting wording in paper.tex no longer matches"
    macro("xSoftRnd", 100 * sv, "{:.1f}"); macro("xXgbRnd", 100 * xr, "{:.1f}")
    full = json.load(open(os.path.join(REPO, "results/official_heldout_summary_official_30k.json")))["partitions"]
    dd = json.load(open(os.path.join(REPO, "results/official_heldout_summary_official_30k_dedup_test.json")))
    rep = full["test_rows_final"] - dd["partitions"]["test_rows_final"]
    macro("testDupRows", rep, "{:,d}"); macro("testDupPct", 100 * rep / full["test_rows_final"], "{:.1f}"); macro("testDedupN", dd["partitions"]["test_rows_final"], "{:,d}")
    macro("offTestRawPct", 100 * dd["partitions"]["official_test_attack_rate"], "{:.1f}")
    ac = {m: v["accuracy"]["mean"] for m, v in dd["models"].items()}
    assert ac["HybridQNN"] < min(ac["XGBoost"], ac["ClassicalMLP"], ac["QNN_Bypassed"], ac["QNN_Frozen"]), "de-duplicated-test wording no longer matches"
    macro("tdByp", 100 * ac["QNN_Bypassed"], "{:.2f}"); macro("tdFrz", 100 * ac["QNN_Frozen"], "{:.2f}")
    macro("tdXgb", 100 * ac["XGBoost"], "{:.2f}"); macro("tdMlp", 100 * ac["ClassicalMLP"], "{:.2f}"); macro("tdHq", 100 * ac["HybridQNN"], "{:.2f}")
    nv3 = R("benchmark/results/v3_novelty.csv"); nv3 = nv3[(nv3.arm == "novel") & (nv3.k == 50)].groupby(["seed", "model"]).auc.mean().unstack()
    macro("novFcFifty", (nv3.full - nv3.classical).mean(), "{:+.4f}")
    e = R("classical/directions/extra.csv")
    # ---------------- extra model families ----------------
    e = R("classical/directions/extra.csv")
    write("tab_xextra.tex", booktabs(["Model", "Acc.\\ random", "Acc.\\ official", "AUC random", "$\\mu$s / flow", "Size (kB)"],
          [[NAME.get(r.model, r.model), pc(r.acc), (pc(r.accB) if r.accB == r.accB else "--"), f3(r.auc), f"{r.us_per_flow:.2f}", f"{r.size_kb:,.0f}"] for r in e.itertuples()], "lrrrrr"))
    # ---------------- unsupervised / few labels ----------------
    u = R("classical/directions/unsup.csv")
    up = u.pivot_table(index=["group", "model"], columns="protocol", values="auc")
    nice = lambda m: m.replace("_", " ").replace("xgb ", "XGBoost, ").replace("%", "\\%")
    write("tab_xunsup.tex", booktabs(["Detector", "AUC random", "AUC official"],
          [[("Benign-only: " if gr.startswith("unsup") else "") + nice(m), f3(r["A_test"]), f3(r["B_official"])] for (gr, m), r in up.iterrows()], "lrr"))
    ub = up.loc["unsupervised_benign_only"]
    macro("xUnsupLo", ub.min().min(), "{:.2f}"); macro("xUnsupHi", ub.max().max(), "{:.2f}")
    fl = up.loc["few_label_xgb"]
    macro("xFewLabelHi", fl["A_test"].max(), "{:.3f}")
    # ---------------- thresholds ----------------
    th = R("classical/directions/thresh.csv"); th = th[th.model == "xgb"]
    rules = [("fixed_0.5", "Fixed at one half"), ("thr_from_val_benign_1%", "Validation benign, 1\\% target"), ("ORACLE_thr_on_test_1%", "Oracle on test, 1\\%"),
             ("thr_from_val_benign_5%", "Validation benign, 5\\% target"), ("ORACLE_thr_on_test_5%", "Oracle on test, 5\\%")]
    rr = []
    for k, lab in rules:
        a = th[(th.rule == k) & (th.protocol == "A_test")].iloc[0]; b = th[(th.rule == k) & (th.protocol == "B_official")].iloc[0]
        rr.append([lab, pc(a.recall), pc(a.fpr), pc(b.recall), pc(b.fpr)])
    write("tab_xthresh.tex", booktabs(["Threshold rule", "Recall random", "FPR random", "Recall official", "FPR official"], rr, "lrrrr"))
    fx = th[(th.rule == "fixed_0.5") & (th.protocol == "B_official")].iloc[0]
    cv = th[(th.rule == "thr_from_val_benign_1%") & (th.protocol == "B_official")].iloc[0]
    macro("xFixedFprB", 100 * fx.fpr, "{:.0f}"); macro("xCalFprB", 100 * cv.fpr, "{:.1f}")
    # ---------------- artefact test ----------------
    a = R("classical/directions/artifact.csv"); ap = a.pivot_table(index=["setting", "n_feat"], columns="protocol", values="acc")
    lab = {"all_features": "All features", "drop_ttl_window_seq(7)": "Drop TTL, window, sequence (7)", "drop_ct_*_counters": "Drop \\texttt{ct\\_*} counters",
           "drop_both": "Drop both"}
    write("tab_xartifact.tex", booktabs(["Feature set", "Features", "Acc.\\ random", "Acc.\\ official"],
          [[lab[st], f"{nf}", pc(r["A_test"]), pc(r["B_official"])] for (st, nf), r in ap.iterrows()], "lrrr"))
    macro("xArtDropB", 100 * (ap.iloc[:, 1].max() - ap.iloc[:, 1].min()), "{:.1f}")
    # ---------------- TON_IoT shortcut ----------------
    j = json.load(open(os.path.join(REPO, "classical/ton/ton_audit.json")))
    macro("tonRaw", j["ton_raw"], "{:,d}"); macro("tonClean", j["ton_clean"], "{:,d}"); macro("tonNoIP", j["ton_clean_ignoring_ip_port"], "{:,d}")
    macro("tonAtkRaw", 100 * j["ton_attack_rate_raw"], "{:.0f}")
    c = R("classical/ton/ton_cross_all.csv"); cx = c[c.model == "xgb"].groupby("exp")[["acc", "auc"]].mean()
    macro("tonAccNoIP", 100 * cx.loc["TON_without_ip_port", "acc"], "{:.1f}"); macro("tonAccWithIP", 100 * cx.loc["TON_WITH_ip_port", "acc"], "{:.1f}")
    macro("tonAccOnlyIP", 100 * cx.loc["TON_ONLY_ip_port_features", "acc"], "{:.1f}"); macro("tonAucOnlyIP", cx.loc["TON_ONLY_ip_port_features", "auc"], "{:.3f}")
    lo = c[c.exp.str.startswith("TON_leave_out")].groupby("exp").recall_unseen.mean()
    macro("tonLoMean", 100 * lo.mean(), "{:.0f}"); macro("tonLoMin", 100 * lo.min(), "{:.0f}"); macro("tonLoMax", 100 * lo.max(), "{:.0f}")
    write("tab_xton.tex", booktabs(["TON\\_IoT features", "Accuracy (\\%)", "AUC"],
          [["Without IP and port", pc(cx.loc["TON_without_ip_port", "acc"]), f3(cx.loc["TON_without_ip_port", "auc"])],
           ["With IP and port", pc(cx.loc["TON_WITH_ip_port", "acc"]), f3(cx.loc["TON_WITH_ip_port", "auc"])],
           ["IP and port only", pc(cx.loc["TON_ONLY_ip_port_features", "acc"]), f3(cx.loc["TON_ONLY_ip_port_features", "auc"])]], "lrr"))
    # ---------------- 10-feature cross-dataset (v2) ----------------
    X = c[c.exp.str.startswith("X_")].copy()
    X["pair"] = X.exp.str[2:].str.replace("_in_domain", " (in domain)").str.replace("_to_", " $\\to$ ")
    xp = X.pivot_table(index="pair", columns="model", values="auc")
    ordp = sorted(xp.index, key=lambda s: ("domain" not in s, s))
    write("tab_xcross.tex", booktabs(["Train $\\to$ test", "Logistic reg.", "Random forest", "XGBoost"], [[p, f3(xp.loc[p, "logreg"]), f3(xp.loc[p, "rf"]), f3(xp.loc[p, "xgb"])] for p in ordp], "lrrr"))
    cr = xp[~xp.index.str.contains("domain")]
    macro("xCrossLo", cr.xgb.min(), "{:.2f}"); macro("xCrossHi", cr.xgb.max(), "{:.2f}"); macro("xCrossBelow", int((cr.xgb < 0.5).sum()), "{:d}")
    macro("xCrossPairs", len(cr), "{:d}"); macro("xCrossIn", xp[xp.index.str.contains("domain")].xgb.mean(), "{:.2f}")
    # ---------------- unlabelled alignment / few labels ----------------
    tf = R("classical/transfer/transfer_fix_all.csv"); tf = tf[tf.src != tf.dst]
    tp = tf.pivot_table(index="variant", columns="model", values="auc")
    vn = {"raw": "Raw", "zscore": "Per-dataset $z$-score", "quantile": "Per-dataset quantile", "coral": "CORAL alignment", "shape": "Shape features only",
          "multisource_zscore": "Two source datasets, $z$-score", "fewlabel_100": "100 labelled target flows", "fewlabel_1000": "1,000 labelled target flows"}
    write("tab_xtransfer.tex", booktabs(["Method", "Logistic reg.", "XGBoost"], [[vn[v], f3(tp.loc[v, "logreg"]), f3(tp.loc[v, "xgb"])] for v in vn if v in tp.index], "lrr"))
    macro("xTfRaw", tp.loc["raw", "xgb"], "{:.2f}"); macro("xTfZ", tp.loc["zscore", "xgb"], "{:.2f}")
    macro("xTfBest", tp.loc[["zscore", "quantile", "coral", "shape", "multisource_zscore"], "xgb"].max(), "{:.2f}")
    macro("xTfFewA", tp.loc["fewlabel_100", "xgb"], "{:.2f}"); macro("xTfFewB", tp.loc["fewlabel_1000", "xgb"], "{:.2f}")
    # ---------------- calibration ----------------
    cs = R("classical/calib/calibration_summary.csv")
    cn = {"fixed_0.5": "Fixed at one half", "source_val_threshold": "Source validation threshold", "target_calibrated": "Target-calibrated"}
    write("tab_xcalib.tex", booktabs(["Method", "Target labels $k$", "FPR target", "AUC", "Recall", "Mean FPR", "Median FPR", "90th pct.\\ FPR"],
          [[cn[r.method], f"{r.k:,d}", f"{100 * r.alpha:.0f}\\%" if r.alpha > 0 else "--", f3(r.auc), pc(r.recall), pc(r.fpr_mean), pc(r.fpr_median), pc(r.fpr_p90)] for r in cs.itertuples()], "lrrrrrrr"))
    k1 = cs[(cs.method == "target_calibrated") & (cs.k == 1000) & (cs.alpha == 0.01)].iloc[0]
    macro("xCalK", int(k1.k), "{:,d}"); macro("xCalFpr", 100 * k1.fpr_mean, "{:.1f}"); macro("xCalAuc", k1.auc, "{:.2f}")
    fx5 = cs[cs.method == "fixed_0.5"].iloc[0]; macro("xFixedFprNew", 100 * fx5.fpr_mean, "{:.0f}")
    # ---------------- grouped splits ----------------
    gs = R("classical/calib/group_splits.csv").groupby("split").acc.agg(["mean", "min", "size"])
    gl = {"TON_by_dst_ip": "TON\\_IoT, destination IP held out", "TON_by_src_ip": "TON\\_IoT, source IP held out",
          "UNSW_leave_out_proto_tcp": "UNSW-NB15, TCP held out", "UNSW_leave_out_proto_udp": "UNSW-NB15, UDP held out"}
    write("tab_xgroup.tex", booktabs(["Split", "Folds", "Mean acc.\\ (\\%)", "Worst fold (\\%)"], [[gl[k], f"{int(r['size'])}", pc(r["mean"]), pc(r["min"])] for k, r in gs.iterrows()], "lrrr"))
    macro("xGrpDst", 100 * gs.loc["TON_by_dst_ip", "mean"], "{:.0f}"); macro("xGrpDstMin", 100 * gs.loc["TON_by_dst_ip", "min"], "{:.0f}")
    macro("xGrpTcp", 100 * gs.loc["UNSW_leave_out_proto_tcp", "mean"], "{:.0f}")
    macro("xGrpGap", 100 * (cx.loc["TON_without_ip_port", "acc"] - gs.loc["TON_by_dst_ip", "mean"]), "{:.0f}")
    # ---------------- active labelling ----------------
    al = R("classical/netflow_dir/active_labelling.csv")
    ap2 = al.pivot_table(index="strategy", columns="k", values="auc")
    sn = {"random": "Random", "uncertainty": "Uncertainty", "diversity": "Diversity", "uncertain_diverse": "Uncertain and diverse", "score_stratified": "Score-stratified"}
    write("tab_xactive.tex", booktabs(["Strategy"] + [f"$k={k}$" for k in ap2.columns], [[sn[s_]] + [f3(ap2.loc[s_, k]) for k in ap2.columns] for s_ in sn], "l" + "r" * len(ap2.columns)))
    kk = max(ap2.columns); macro("xActRand", ap2.loc["random", kk], "{:.2f}"); macro("xActUnc", ap2.loc["uncertainty", kk], "{:.2f}"); macro("xActK", int(kk), "{:d}")
    # ---------------- drift ----------------
    dj = json.load(open(os.path.join(REPO, "classical/netflow_dir/drift_summary.json")))
    macro("xDriftKs", dj["ks_mean"]["spearman_vs_auc"], "{:+.2f}"); macro("xDriftConf", dj["mean_conf"]["spearman_vs_auc"], "{:+.2f}")
    # ---------------- evasion ----------------
    ev = R("classical/netflow_dir/evasion.csv"); ep = ev.pivot_table(index="model", columns="eps_log1p", values="evasion_success")
    en = {"xgb": "XGBoost", "rf": "Random forest", "logreg": "Logistic regression", "xgb_advtrain": "XGBoost, adversarially trained"}
    write("tab_xevasion.tex", booktabs(["Model"] + [f"$\\epsilon={e_}$" for e_ in ep.columns], [[en[m]] + [pc(ep.loc[m, e_]) for e_ in ep.columns] for m in en if m in ep.index], "l" + "r" * len(ep.columns)))
    macro("xEvXgb", 100 * ep.loc["xgb"].max(), "{:.0f}"); macro("xEvLogLo", 100 * ep.loc["logreg"].min(), "{:.0f}"); macro("xEvLogHi", 100 * ep.loc["logreg"].max(), "{:.0f}")
    # ---------------- feature stability ----------------
    fs = json.load(open(os.path.join(REPO, "classical/netflow_dir/feature_stability.json")))
    for ds, tag in (("UNSW", "Unsw"), ("TON", "Ton"), ("CIC18", "Cic")):
        top = list(fs["top5_per_dataset"][ds].items())[0]
        macro(f"xTop{tag}", "\\texttt{" + top[0].replace("_", "\\_") + "}", str); macro(f"xTop{tag}Share", 100 * top[1], "{:.0f}")
    rs = list(fs["importance_rank_spearman"].values()); macro("xRankLo", min(rs), "{:.2f}"); macro("xRankHi", max(rs), "{:.2f}")

    # ================= quantum, rebuilt pipeline (v2 NetFlow + original UNSW) =================
    ab = R("quantum/results/ablation_stats.csv")
    macro("qAblSeeds", int(ab.n.max()), "{:d}")
    ind = ab[(ab["eval"] == "in_domain") & (ab.metric == "auc")]
    def cmp_(df, a_, b_):
        r = df[(df.a == a_) & (df.b == b_)].set_index("dataset"); return r
    cols = [("full", "bypass", "Full$-$Bypassed"), ("full", "frozen", "Full$-$Frozen"), ("xgb", "full", "XGBoost$-$Full")]
    rows = []
    for d_ in ["UNSW_orig", "NF_UNSW", "NF_TON", "NF_CIC18"]:
        rows.append([DS[d_]] + [cell(*cmp_(ind, a_, b_).loc[d_, ["mean_diff", "ci_lo", "ci_hi"]]) for a_, b_, _ in cols])
    write("tab_qabl.tex", booktabs(["Dataset"] + [c_[2] for c_ in cols], rows, "lrrr"))
    fb = cmp_(ind, "full", "bypass"); ff = cmp_(ind, "full", "frozen"); xf = cmp_(ind, "xgb", "full")
    macro("qAblFbMax", fb.mean_diff.abs().max(), "{:.4f}"); macro("qAblFfMax", ff.mean_diff.abs().max(), "{:.4f}"); macro("qAblXfMin", xf.mean_diff.min(), "{:+.4f}")
    macro("qAblXfMax", xf.mean_diff.max(), "{:+.4f}")
    zs = ab[ab["eval"].str.startswith("zeroshot") & (ab.metric == "auc")]
    for a_, b_, tag in (("full", "bypass", "Fb"), ("full", "frozen", "Ff"), ("xgb", "full", "Xf")):
        z_ = zs[(zs.a == a_) & (zs.b == b_)].mean_diff; macro(f"qZs{tag}", z_.mean(), "{:+.4f}")
    macro("qZsN", int(len(zs[(zs.a == "full") & (zs.b == "bypass")])), "{:d}")
    # Full versus XGBoost, cell by cell (mean AUC over seeds): where does Full come out ahead?
    _a = R("quantum/results/ablation_30seeds.csv").groupby(["dataset", "eval", "model"]).auc.mean().unstack("model")
    _ahead = _a.full > _a.xgb
    macro("xgbCells", int(len(_a)), "{:d}"); macro("xgbAheadCells", int(_ahead.sum()), "{:d}")
    macro("xgbAheadInDom", int(_ahead[[e == "in_domain" for _, e in _a.index]].sum()), "{:d}")
    _n = R("quantum/results/novel_family.csv").groupby(["dataset", "family", "k", "model"]).auc.mean().unstack("model")
    macro("xgbNovelCells", int(len(_n)), "{:d}"); macro("xgbNovelAhead", int((_n.full > _n.xgb).sum()), "{:d}")
    _f = R("quantum/results/fewlabel.csv").groupby(["pair", "k", "model"]).auc.mean().unstack("model")
    macro("xgbFewCells", int(len(_f)), "{:d}"); macro("xgbFewAhead", int((_f.full > _f.xgb).sum()), "{:d}")
    # Residual feature-level duplicates in the legacy NetFlow-v2 samples (audit finding 8) and the feature-dedup sensitivity run
    _v2 = json.load(open(os.path.join(REPO, "results", "v2_sample_dup_check.json")))
    for _k, _t in (("UNSW-NB15", "Unsw"), ("ToN-IoT", "Ton"), ("CSE-CIC-IDS2018", "Cic")):
        macro(f"vtwoDup{_t}", _v2[_k]["rows_sharing_feature_vector"], "{:d}"); macro(f"vtwoDup{_t}Pct", 100 * _v2[_k]["fraction_sharing"], "{:.1f}")
        macro(f"vtwoTwin{_t}Pct", 100 * _v2[_k]["test_twin_in_train_fraction_mean"], "{:.1f}")
    _sn = R("quantum/results/ablation_featdedup_5seeds.csv"); _sn = _sn[_sn["eval"] == "in_domain"]
    _so = R("quantum/results/ablation_30seeds.csv"); _so = _so[(_so["eval"] == "in_domain") & _so.dataset.isin(_sn.dataset.unique()) & _so.seed.isin(_sn.seed.unique())]
    _pn = _sn.pivot_table(index=["dataset", "seed"], columns="model", values="auc"); _po = _so.pivot_table(index=["dataset", "seed"], columns="model", values="auc")
    _drop = (_po.groupby("dataset").mean() - _pn.groupby("dataset").mean()).stack()
    macro("sensSeeds", int(_sn.seed.nunique()), "{:d}"); macro("sensDropMin", float(_drop.min()), "{:.4f}"); macro("sensDropMax", float(_drop.max()), "{:.4f}")
    macro("sensXgbWins", int((_pn.xgb > _pn.full).sum()), "{:d}"); macro("sensXgbOf", int(len(_pn)), "{:d}")
    for _d, _t in (("NF_UNSW", "Unsw"), ("NF_CIC18", "Cic")):
        macro(f"sensFb{_t}Old", float((_po.loc[_d].full - _po.loc[_d].bypass).mean()), "{:+.4f}"); macro(f"sensFb{_t}New", float((_pn.loc[_d].full - _pn.loc[_d].bypass).mean()), "{:+.4f}")
    macro("xgbZsLowest", float(_a.loc[[e.startswith("zeroshot") for _, e in _a.index], "xgb"].min()), "{:.2f}")
    zf = zs[(zs.a == "full") & (zs.b == "bypass")].mean_diff; macro("qZsFbMin", zf.min(), "{:+.3f}"); macro("qZsFbMax", zf.max(), "{:+.3f}")
    zrows = []
    for (d_, ev_), _g in zs.groupby(["dataset", "eval"]):
        row = [f"{DS[d_]} $\\to$ {DS['NF_' + ev_.split('_NF_')[1]] if False else DS.get('NF_' + ev_.split('NF_')[1], ev_)}"]
        for a_, b_ in (("full", "bypass"), ("full", "frozen"), ("xgb", "full")):
            r_ = _g[(_g.a == a_) & (_g.b == b_)].iloc[0]; row.append(cell(r_.mean_diff, r_.ci_lo, r_.ci_hi))
        zrows.append(row)
    write("tab_qzs.tex", booktabs(["Train $\\to$ test", "Full$-$Bypassed", "Full$-$Frozen", "XGBoost$-$Full"], zrows, "lrrr"))
    ct = R("quantum/results/control_stats.csv")
    rows = []
    for d_ in ["UNSW_orig", "NF_UNSW", "NF_TON", "NF_CIC18"]:
        sub = ct[(ct.dataset == d_) & (ct.a == "full")].set_index("b")
        rows.append([DS[d_]] + [cell(*sub.loc[b_, ["mean_diff", "ci_lo", "ci_hi"]]) + f" ({int(sub.loc[b_, 'wins_a'])}/{int(sub.loc[b_, 'n'])})" for b_ in ("classical", "mlp")])
    write("tab_qctrl.tex", booktabs(["Dataset", "Full$-$matched classical (wins)", "Full$-$MLP head (wins)"], rows, "lrr"))
    cc = ct[(ct.a == "full") & (ct.b == "classical")]; macro("qCtrlClsMin", cc.mean_diff.min(), "{:+.4f}"); macro("qCtrlClsMax", cc.mean_diff.max(), "{:+.4f}")
    cm = ct[(ct.a == "full") & (ct.b == "mlp")]; macro("qCtrlMlpMin", cm.mean_diff.min(), "{:+.4f}"); macro("qCtrlMlpMax", cm.mean_diff.max(), "{:+.4f}")
    ks = R("quantum/results/kernel_stats.csv"); rows = []
    for (d_, dm), g_ in ks.groupby(["dataset", "dim"]):
        g_ = g_.set_index("b"); rows.append([DS[d_], f"{dm}"] + [cell(*g_.loc[b_, ["mean_diff", "ci_lo", "ci_hi"]]) for b_ in ("rbf_svm", "rff_control")])
    write("tab_qkern.tex", booktabs(["Dataset", "Qubits", "Quantum kernel$-$RBF-SVM", "Quantum kernel$-$RFF control"], rows, "lrrr"))
    kr = ks[ks.b == "rbf_svm"]; macro("qKernLo", kr.mean_diff.min(), "{:+.4f}"); macro("qKernHi", kr.mean_diff.max(), "{:+.4f}")
    sw = R("quantum/results/sweep_stats.csv"); rows = []
    for (d_, nq, rp), g_ in sw.groupby(["dataset", "nq", "reps"]):
        g_ = g_.set_index("b"); rows.append([DS[d_], f"{nq}", f"{rp}"] + [cell(*g_.loc[b_, ["mean_diff", "ci_lo", "ci_hi"]]) for b_ in ("classical", "frozen")])
    write("tab_qsweep.tex", booktabs(["Dataset", "Qubits", "Repetitions", "Full$-$matched classical", "Full$-$Frozen"], rows, "lrrrr"))
    fr = sw[sw.b == "frozen"]; macro("qSwFrMax", fr.mean_diff.abs().max(), "{:.4f}")
    nz = R("quantum/results/noise.csv"); ng = nz.groupby("dataset")[["auc_noiseless", "auc_noisy", "auc_noisy_shots", "auc_noisy_shots_readoutcorr"]].mean()
    write("tab_qnoise.tex", booktabs(["Dataset", "Noiseless", "Gate noise", "Gate noise + shots", "+ readout correction"], [[DS[d_]] + [f"{r_[c_]:.4f}" for c_ in ng.columns] for d_, r_ in ng.iterrows()], "lrrrr"))
    macro("qNoiseMax", (ng.auc_noiseless - ng[["auc_noisy", "auc_noisy_shots"]].min(axis=1)).abs().max(), "{:.4f}")
    fw = R("quantum/results/fewlabel_stats.csv"); rows = []
    for r in fw.itertuples():
        rows.append([f"{r.k:,d}", f"{NAME.get(r.a, r.a)}$-$" + NAME.get(r.b, r.b), cell(r.mean_diff, r.ci_lo, r.ci_hi), f"{r.p_holm:.3f}"])
    write("tab_qfew.tex", booktabs(["Target labels $k$", "Comparison", "AUC difference", "Holm $p$"], rows, "llrr"))
    macro("qFewXgb", fw[(fw.a == "full") & (fw.b == "xgb")].mean_diff.mean(), "{:+.3f}")
    nv = R("quantum/results/novel_stats.csv"); nv = nv[nv.metric == "auc"]; rows = []
    for r in nv.itertuples():
        rows.append([f"{r.k}", f"{NAME.get(r.a, r.a)}$-$" + NAME.get(r.b, r.b), cell(r.mean_diff, r.ci_lo, r.ci_hi), f"{r.a_wins}/{r.n}", f"{r.p_holm:.3f}"])
    write("tab_qnov.tex", booktabs(["Shots $k$", "Comparison", "AUC difference", "Wins", "Holm $p$"], rows, "llrrr"))
    x0 = nv[(nv.a == "xgb") & (nv.b == "full")]; macro("qNovXfLo", x0.mean_diff.min(), "{:+.3f}"); macro("qNovXfHi", x0.mean_diff.max(), "{:+.3f}")
    x1 = nv[(nv.a == "full") & (nv.b == "classical")].set_index("k")
    macro("qNovFcLo", x1.loc[[0, 5, 20]].mean_diff.min(), "{:+.3f}"); macro("qNovFcHi", x1.loc[[0, 5, 20]].mean_diff.max(), "{:+.3f}"); macro("qNovFcFifty", x1.loc[50].mean_diff, "{:+.3f}")
    assert (x1.loc[[0, 5, 20]].p_holm > 0.05).all() and x1.loc[50].p_holm < 0.05, "novel-family wording in paper.tex no longer matches"
    macro("qNovFam", int(nv.n.max()), "{:d}")
