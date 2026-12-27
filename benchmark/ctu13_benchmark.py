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

def build_feature_frames(
    fit_frame: pd.DataFrame,
    *transform_frames: pd.DataFrame,
) -> list[np.ndarray]:
    numeric = ["Dur", "TotPkts", "TotBytes", "SrcBytes", "sTos", "dTos"]
    proto_categories = sorted(fit_frame["Proto"].astype(str).unique().tolist())

    def build(frame: pd.DataFrame) -> np.ndarray:
        numeric_values = frame[numeric].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        proto_values = pd.DataFrame(
            {
                f"Proto_{proto}": frame["Proto"].astype(str).eq(proto).astype(int)
                for proto in proto_categories
            },
            index=frame.index,
        )
        return pd.concat([numeric_values, proto_values], axis=1).to_numpy()

    return [build(frame) for frame in (fit_frame, *transform_frames)]


def run_benchmark(path: Path = DATA_PATH, seeds: tuple[int, ...] = (42, 43, 44, 45, 46)) -> pd.DataFrame:
    frame = load_binary_flows(path)
    y = frame["label"].to_numpy(dtype=int)

    cut = int(0.60 * len(frame))
    train_idx = np.arange(cut)
    test_idx = np.arange(cut, len(frame))
    train_end_timestamp = frame.iloc[cut - 1]["timestamp"].isoformat()
    test_start_timestamp = frame.iloc[cut]["timestamp"].isoformat()
    test_end_timestamp = frame.iloc[-1]["timestamp"].isoformat()
    n_normal = int((y == 0).sum())
    n_botnet = int((y == 1).sum())
    train_normal = int((y[train_idx] == 0).sum())
    train_botnet = int((y[train_idx] == 1).sum())
    test_normal = int((y[test_idx] == 0).sum())
    test_botnet = int((y[test_idx] == 1).sum())
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        train_permutation = rng.permutation(train_idx)
        cal_cut = int(0.80 * len(train_permutation))
        fit_idx = train_permutation[:cal_cut]
        cal_idx = train_permutation[cal_cut:]
        fit_frame = frame.iloc[fit_idx]
        cal_frame = frame.iloc[cal_idx]
        test_frame = frame.iloc[test_idx]
        X_fit, X_cal, X_test = build_feature_frames(
            fit_frame,
            cal_frame,
            test_frame,
        )
        y_fit, y_cal, y_test = y[fit_idx], y[cal_idx], y[test_idx]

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
                "n_binary_labeled": len(frame),
                "n_normal": n_normal,
                "n_botnet": n_botnet,
                "normal_prevalence": n_normal / len(frame),
                "botnet_prevalence": n_botnet / len(frame),
                "n_first60_normal": train_normal,
                "n_first60_botnet": train_botnet,
                "n_test_normal": test_normal,
                "n_test_botnet": test_botnet,
                "holdout_train_end_timestamp": train_end_timestamp,
                "holdout_test_start_timestamp": test_start_timestamp,
                "holdout_test_end_timestamp": test_end_timestamp,
                "seed_summary_type": "IQR across 5 seeds; fixed test holdout",
                "claim_status": "reproducible_local_evidence",
                "label_provenance_caveat": "publisher-supplied Normal/Botnet labels; not independent ground truth or MAWILab detector-consensus labels",
                "model_fairness_caveat": "RBF OCSVM is normal-only; logistic, RandomForest, and XGBoost are supervised on Normal/Botnet fit rows",
                "detection_delay_status": "not_reported: no botnet episode identifiers",
                **metrics,
            })
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, group in results.groupby("model", sort=True):
        row = {"model": model, "n_runs": len(group)}
        for metric in ["recall", "false_positive_rate", "false_alerts_per_million_flows"]:
            row[f"{metric}_median_across_seeds"] = float(group[metric].median())
            row[f"{metric}_iqr_low_across_seeds"] = float(group[metric].quantile(0.25))
            row[f"{metric}_iqr_high_across_seeds"] = float(group[metric].quantile(0.75))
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
        "claim_status": "reproducible_local_evidence",
        "direction": 2,
        "dataset": (
            args.data.relative_to(REPO_ROOT).as_posix()
            if args.data.is_absolute() and args.data.is_relative_to(REPO_ROOT)
            else str(args.data)
        ),
        "binary_task": "Normal=0, Botnet=1, Background excluded",
        "split_type": "chronological 60/40 with random 80/20 training/calibration",
        "seed_summary_type": "IQR across 5 seeds; fixed test holdout across seeds",
        "target_fpr": 0.01,
        "detection_delay": "not_reported_without_botnet_episode_identifiers",
        "label_provenance_caveat": "publisher-supplied Normal/Botnet labels; not independent ground truth or detector-consensus labels",
        "model_fairness_caveat": "RBF OCSVM is normal-only; logistic, RandomForest, and XGBoost are supervised on Normal/Botnet fit rows",
        "binary_row_counts": {
            "n_binary_labeled": int(results["n_binary_labeled"].iloc[0]),
            "n_normal": int(results["n_normal"].iloc[0]),
            "n_botnet": int(results["n_botnet"].iloc[0]),
            "normal_prevalence": float(results["n_normal"].iloc[0] / results["n_binary_labeled"].iloc[0]),
            "botnet_prevalence": float(results["n_botnet"].iloc[0] / results["n_binary_labeled"].iloc[0]),
        },
        "holdout_boundaries": {
            "train_end_timestamp": results["holdout_train_end_timestamp"].iloc[0],
            "test_start_timestamp": results["holdout_test_start_timestamp"].iloc[0],
            "test_end_timestamp": results["holdout_test_end_timestamp"].iloc[0],
            "n_first60_normal": int(results["n_first60_normal"].iloc[0]),
            "n_first60_botnet": int(results["n_first60_botnet"].iloc[0]),
            "n_test_normal": int(results["n_test_normal"].iloc[0]),
            "n_test_botnet": int(results["n_test_botnet"].iloc[0]),
        },
        "summary": summary.to_dict(orient="records"),
    }, indent=2) + "\n")
    print(summary.to_string(index=False))
    print(f"Wrote {detailed}")
    print(f"Wrote {summary_csv}")


if __name__ == "__main__":
    main()
