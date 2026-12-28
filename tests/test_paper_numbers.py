"""The manuscript may contain no typed result numbers: results enter only via generated macros/tables."""
import json
import os
import re

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(REPO, "paper", "paper.tex")


def _prose_lines():
    for line in open(TEX, encoding="utf-8"):
        body = re.split(r"(?<!\\)%", line)[0]
        if "\\bibitem" in body or "\\documentclass" in body or "allow-literal" in line:
            continue
        yield body


# Hyperparameters / environment constants are configuration, not results.
ALLOWED = [r"TLS~1\.3", r"OpenSSL 3\.5\.0", r"learning rate 0\.\d+", r"\$p=0\.5\$", r"Python 3\.11", r"margin=0\.8in", r"\$p<0\.05\$", r"more than 0\.01 in", r"XGBoost versions \(2\.1\.4, 3\.0\.5\)"]


def test_no_typed_decimal_results_in_manuscript():
    def scrub(line):
        for pattern in ALLOWED:
            line = re.sub(pattern, "", line)
        return line

    offenders = [l.strip() for l in _prose_lines() if re.search(r"(?<![\\\w])\d+\.\d+", scrub(l))]
    assert not offenders, offenders[:3]


def test_every_macro_used_is_generated():
    text = open(TEX, encoding="utf-8").read()
    gen = open(os.path.join(REPO, "paper", "generated_numbers.tex"), encoding="utf-8").read()
    defined = set(re.findall(r"\\newcommand\{\\(\w+)\}", gen))
    used = {m for m in re.findall(r"\\([A-Za-z]+)\{\}", text) if m[0].islower()}
    result_like = {m for m in used if m in defined or re.match(r"(acc|auc|fpr|params|off|pFour|sample|shuffle|thread|noise|mae|mit|boot|perm|topFeat|p[A-Z]|d[A-Z])", m)}
    assert result_like <= defined, sorted(result_like - defined)


def test_generated_numbers_match_json():
    gen = open(os.path.join(REPO, "paper", "generated_numbers.tex"), encoding="utf-8").read()
    data = json.load(open(os.path.join(REPO, "results", "PAPER_NUMBERS.json")))
    for key, value in data.items():
        assert f"\\newcommand{{\\{key}}}{{{value}}}" in gen


def test_no_typed_integer_counts_in_prose():
    """Counts such as '14 of 186' are results too; they must come from macros."""
    offenders = [l.strip() for l in _prose_lines() if re.search(r"(?<![\\\w{])\d[\d,{}]* of (?:the )?\d", l)]
    assert not offenders, offenders[:3]


def test_ctu13_operational_table_matches_committed_protocol_summaries():
    import pandas as pd

    table = open(os.path.join(REPO, "paper", "tab_ctu13_operational.tex"), encoding="utf-8").read()
    benchmark = os.path.join(REPO, "benchmark", "results")
    settings = [
        ("Within-scenario future time", "future_time", "recall_median", "false_positive_rate_median",
         "false_alerts_per_million_normal_median"),
        ("Held-out family", "leave_family", "median_recall", "median_fpr",
         "median_false_alerts_per_million_normal"),
        ("Held-out scenario", "leave_scenario", "median_recall", "median_fpr",
         "median_false_alerts_per_million_normal"),
    ]
    model_names = {
        "1-NN-Normal-Distance": "1-NN (Normal-only distance)",
        "Logistic-Control": "Logistic regression",
        "RandomForest-Control": "Random Forest",
        "RBF-OneClassSVM": "RBF one-class SVM",
        "XGBoost": "XGBoost",
    }
    for setting, protocol, recall_col, fpr_col, alerts_col in settings:
        summary_path = os.path.join(benchmark, f"ctu13_13_scenarios_{protocol}_summary.csv")
        detail_path = os.path.join(benchmark, f"ctu13_13_scenarios_{protocol}_detailed.csv")
        summary = pd.read_csv(summary_path).set_index("model")
        detailed = pd.read_csv(detail_path)
        gate_counts = (
            detailed.assign(
                passed=detailed["false_positive_rate"].le(0.002)
                & (detailed["status"].eq("scored") if "status" in detailed else True)
            )
            .groupby("model")["passed"]
            .sum()
        )
        for model, label in model_names.items():
            if model not in summary.index:
                continue
            result = summary.loc[model]
            recall, fpr, alerts = result[recall_col], result[fpr_col], result[alerts_col]
            expected = (
                f"{setting} & {label} & "
                f"{recall:.3f}" if pd.notna(recall) else f"{setting} & {label} & --"
            )
            expected += f" & {100 * fpr:.2f}\\% & {alerts:,.0f} & {int(gate_counts[model])}/13 \\\\"
            assert expected in table


def test_ctu13_future_time_random_forest_report_matches_operational_table():
    report = open(
        os.path.join(REPO, "research", "CTU13_OPERATIONAL_RESULTS.md"),
        encoding="utf-8",
    ).read()
    table = open(
        os.path.join(REPO, "paper", "tab_ctu13_operational.tex"),
        encoding="utf-8",
    ).read()
    assert "| Future time | Random Forest | 0.968 | 0.29% | 2,874 | 3/13 |" in report
    assert "Future time | Random Forest | 0.973 | 0.457% | 4,568 | 4/13" not in report
    assert (
        "Within-scenario future time & Random Forest & 0.968 & 0.29\\% & 2,874 & 3/13"
        in table
    )
