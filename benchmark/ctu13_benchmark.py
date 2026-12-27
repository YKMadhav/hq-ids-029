"""Direction 2: minimal CTU-13 Scenario 42 benchmark.

Uses the authoritative bidirectional labeled NetFlow file under datasets/raw.
The raw file is CC-BY 2.0 and remains outside git.  Unknown Background flows
are excluded; the binary task is Normal (0) vs Botnet (1).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = REPO_ROOT / "datasets" / "raw" / "ctu13" / "scenario42" / "capture20110810.binetflow"
OUTPUT_DIR = REPO_ROOT / "benchmark" / "results"


def load_binary_flows(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["timestamp"] = pd.to_datetime(frame["StartTime"], format="%Y/%m/%d %H:%M:%S.%f")
    frame["label"] = np.select(
        [
            frame["Label"].str.contains("Botnet", case=False, regex=False),
            frame["Label"].str.contains("Normal", case=False, regex=False),
        ],
        [1, 0],
        default=-1,
    )
    frame = frame[frame["label"] >= 0].copy()
    frame = frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
    return frame


def threshold_at_fpr(y_cal: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01) -> float:
    benign = scores[np.asarray(y_cal) == 0]
    if len(benign) == 0:
        raise ValueError("CTU-13 calibration split has no Normal flows")
    return float(np.quantile(benign, 1.0 - target_fpr, method="higher"))


def operational_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_score) >= threshold
    tn = int(((y_true == 0) & (~y_pred)).sum())
    fp = int(((y_true == 0) & y_pred).sum())
    fn = int(((y_true == 1) & (~y_pred)).sum())
    tp = int(((y_true == 1) & y_pred).sum())
    benign = tn + fp
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "recall": float(recall),
        "false_positive_rate": float(fp / benign) if benign else 0.0,
        "false_alerts_per_million_flows": float(fp * 1_000_000 / benign) if benign else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def run_benchmark(path: Path = DATA_PATH, seeds: tuple[int, ...] = (42, 43, 44, 45, 46)) -> pd.DataFrame:
    frame = load_binary_flows(path)
    numeric = ["Dur", "TotPkts", "TotBytes", "SrcBytes", "sTos", "dTos"]
    proto = pd.get_dummies(frame["Proto"].astype(str), prefix="Proto")
    X = pd.concat([frame[numeric], proto], axis=1).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = frame["label"].to_numpy(dtype=int)
    timestamps = frame["timestamp"]

    cut = int(0.60 * len(frame))
    train_idx = np.arange(cut)
    test_idx = np.arange(cut, len(frame))
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        train_permutation = rng.permutation(train_idx)
        cal_cut = int(0.80 * len(train_permutation))
        fit_idx = train_permutation[:cal_cut]
        cal_idx = train_permutation[cal_cut:]
        X_fit, y_fit = X.iloc[fit_idx].to_numpy(), y[fit_idx]
        X_cal, y_cal = X.iloc[cal_idx].to_numpy(), y[cal_idx]
        X_test, y_test = X.iloc[test_idx].to_numpy(), y[test_idx]

        scaler = StandardScaler().fit(X_fit)
        Z_fit = scaler.transform(X_fit)
        Z_cal = scaler.transform(X_cal)
        Z_test = scaler.transform(X_test)

        models: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        normal_fit = Z_fit[y_fit == 0]
        ocsvm = OneClassSVM(kernel="rbf", nu=0.01, gamma="scale").fit(normal_fit)
        models["RBF-OneClassSVM"] = (
            -ocsvm.decision_function(Z_cal).ravel(),
            -ocsvm.decision_function(Z_test).ravel(),
        )

        logistic = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
        )
        logistic.fit(Z_fit, y_fit)
        models["Logistic-Control"] = (
            logistic.predict_proba(Z_cal)[:, 1],
            logistic.predict_proba(Z_test)[:, 1],
        )

        rf = RandomForestClassifier(
            n_estimators=150,
            class_weight="balanced",
            n_jobs=2,
            random_state=seed,
        )
        rf.fit(Z_fit, y_fit)
        models["RandomForest-Control"] = (
            rf.predict_proba(Z_cal)[:, 1],
            rf.predict_proba(Z_test)[:, 1],
        )

        if XGBClassifier is not None:
            xgb = XGBClassifier(
                n_estimators=150,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="binary:logistic",
                eval_metric="logloss",
                n_jobs=2,
                random_state=seed,
            )
            xgb.fit(Z_fit, y_fit)
            models["XGBoost"] = (
                xgb.predict_proba(Z_cal)[:, 1],
                xgb.predict_proba(Z_test)[:, 1],
            )

        for name, (cal_scores, test_scores) in models.items():
            threshold = threshold_at_fpr(y_cal, cal_scores)
            metrics = operational_metrics(y_test, test_scores, threshold)
            rows.append({
                "seed": seed,
                "model": name,
                "target_fpr": 0.01,
                "threshold": threshold,
                "n_train": len(fit_idx),
                "n_calibration": len(cal_idx),
                "n_test": len(test_idx),
                "claim_status": "verified_cc_by_2_local_ctu13_scenario42",
                "detection_delay_status": "not_reported: no botnet episode identifiers",
                **metrics,
            })
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, group in results.groupby("model", sort=True):
        row = {"model": model, "n_runs": len(group)}
        for metric in ["recall", "false_positive_rate", "false_alerts_per_million_flows"]:
            row[f"{metric}_median"] = float(group[metric].median())
            row[f"{metric}_q25"] = float(group[metric].quantile(0.25))
            row[f"{metric}_q75"] = float(group[metric].quantile(0.75))
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    results = run_benchmark(args.data)
    summary = summarize(results)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    detailed = args.output_dir / "direction2_ctu13_detailed.csv"
    summary_csv = args.output_dir / "direction2_ctu13_summary.csv"
    report_json = args.output_dir / "direction2_ctu13_summary.json"
    results.to_csv(detailed, index=False)
    summary.to_csv(summary_csv, index=False)
    report_json.write_text(json.dumps({
        "claim_status": "verified_cc_by_2_local_ctu13_scenario42",
        "direction": 2,
        "dataset": str(args.data),
        "binary_task": "Normal=0, Botnet=1, Background excluded",
        "split_type": "chronological 60/40 with random 80/20 training/calibration",
        "target_fpr": 0.01,
        "detection_delay": "not_reported_without_botnet_episode_identifiers",
        "summary": summary.to_dict(orient="records"),
    }, indent=2) + "\n")
    print(summary.to_string(index=False))
    print(f"Wrote {detailed}")
    print(f"Wrote {summary_csv}")


if __name__ == "__main__":
    main()
