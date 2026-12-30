"""Summarize per-scenario novel-detection results at each target FPR."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


DEFAULT_RESULTS = Path(__file__).resolve().parent / "novel_detection" / "results"
GROUP_COLUMNS = [
    "protocol", "seed", "detector", "threshold_method", "target_fpr",
]


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    required = set(GROUP_COLUMNS + [
        "scenario", "status", "fpr_status", "recall_status",
        "false_positive_rate", "recall", "seed",
    ])
    missing = required.difference(results.columns)
    if missing:
        raise ValueError(f"result table missing columns: {sorted(missing)}")

    scored = results.loc[
        results["status"].eq("scored") & results["fpr_status"].eq("scored")
    ].copy()
    scored["false_positive_rate"] = pd.to_numeric(
        scored["false_positive_rate"], errors="coerce"
    )
    scored["recall"] = pd.to_numeric(scored["recall"], errors="coerce")
    scored["seed"] = pd.to_numeric(scored["seed"], errors="coerce")
    rows: list[dict[str, object]] = []
    for key, group in scored.groupby(
        GROUP_COLUMNS,
        dropna=False,
        sort=True,
    ):
        fpr = group["false_positive_rate"].dropna() * 100
        recall = group.loc[
            group["recall_status"].eq("scored"), "recall"
        ].dropna() * 100
        detector = str(group["detector"].iloc[0])
        target_fpr = float(group["target_fpr"].iloc[0])
        rows.append({
            **dict(zip(GROUP_COLUMNS, key)),
            "target_fpr_pct": target_fpr * 100,
            "fpr_unit": "edge-windows" if detector == "benign_group_edge" else "flows",
            "n_scenarios": int(group["scenario"].nunique()),
            "n_fpr_observations": int(fpr.size),
            "median_realized_fpr_pct": float(fpr.median()) if not fpr.empty else None,
            "min_realized_fpr_pct": float(fpr.min()) if not fpr.empty else None,
            "max_realized_fpr_pct": float(fpr.max()) if not fpr.empty else None,
            "n_recall_scorable_scenarios": int(recall.size),
            "n_recall_unscorable_scenarios": int(
                group["recall_status"].ne("scored").sum()
            ),
            "median_recall_pct": float(recall.median()) if not recall.empty else None,
            "min_recall_pct": float(recall.min()) if not recall.empty else None,
            "max_recall_pct": float(recall.max()) if not recall.empty else None,
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", type=Path,
        default=DEFAULT_RESULTS / "per_scenario.csv",
    )
    parser.add_argument(
        "--output", type=Path,
        default=DEFAULT_RESULTS / "strict_fpr_summary.csv",
    )
    args = parser.parse_args()
    summary = summarize_results(pd.read_csv(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)
    print(f"Wrote {len(summary)} summary rows to {args.output}")


if __name__ == "__main__":
    main()
