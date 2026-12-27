"""Direction 5: pure-local MAWI-style alarm-volume and drift stress harness.

No MAWI or MAWILab data are downloaded or used.  This synthetic backbone stress
uses the repository's authorized synthetic flow data.  Labels remain synthetic
ground truth labels, not MAWILab detector-consensus labels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark.operational_benchmark import operational_metrics, threshold_at_fpr

DATA_PATH = REPO_ROOT / "data" / "synthetic_flows.csv"
OUTPUT_DIR = REPO_ROOT / "benchmark" / "results"


def chronological_stress_windows(
    frame: pd.DataFrame,
) -> list[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    ordered = frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * 0.40)
    val_end = int(n * 0.50)
    windows = []
    for i in range(5):
        test_end = int(n * (0.60 + i * 0.10))
        test_start = test_end - int(n * 0.10)
        windows.append((
            ordered.iloc[:train_end].copy(),
            ordered.iloc[train_end:val_end].copy(),
            ordered.iloc[test_start:test_end].copy(),
        ))
    return windows


def apply_synthetic_drift(
    data: np.ndarray,
    strength: float,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    direction = rng.choice([-1.0, 1.0], size=data.shape[1])
    return data * (1.0 + 0.25 * strength) + direction * strength


def mean_feature_ks(reference: np.ndarray, stressed: np.ndarray) -> float:
    return float(np.mean([
        ks_2samp(reference[:, i], stressed[:, i]).statistic
        for i in range(reference.shape[1])
    ]))


def run_benchmark(
    data_path: Path = DATA_PATH,
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
) -> pd.DataFrame:
    frame = pd.read_csv(data_path)
    feature_cols = [
        c for c in frame.select_dtypes(include=[np.number]).columns
        if c not in {"timestamp", "src_port", "dst_port", "protocol", "label"}
    ]
    rows = []
    for seed in seeds:
        train, calibration, test_template = chronological_stress_windows(frame)[0]
        X_train = train[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
        X_cal = calibration[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
        y_train = train["label"].to_numpy(dtype=int)
        y_cal = calibration["label"].to_numpy(dtype=int)

        scaler = StandardScaler().fit(X_train)
        Z_train = np.clip(scaler.transform(X_train), -5.0, 5.0)
        Z_cal = np.clip(scaler.transform(X_cal), -5.0, 5.0)

        ocsvm = OneClassSVM(kernel="rbf", nu=0.01, gamma="scale")
        ocsvm.fit(Z_train[y_train == 0])

        logistic = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=seed,
            ),
        )
        logistic.fit(Z_train, y_train)

        xgb_model = None
        if XGBClassifier is not None:
            xgb_model = XGBClassifier(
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
            xgb_model.fit(Z_train, y_train)

        val_ocsvm = -ocsvm.decision_function(Z_cal).ravel()
        val_logistic = logistic.predict_proba(Z_cal)[:, 1]
        val_xgb = (
            xgb_model.predict_proba(Z_cal)[:, 1]
            if xgb_model is not None
            else val_logistic
        )

        windows = chronological_stress_windows(frame)
        strengths = (0.0, 0.25, 0.50, 0.75, 1.00)
        for strength, (_, _, test) in zip(strengths, windows):
            X_test = test[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
            y_test = test["label"].to_numpy(dtype=int)
            Z_test = np.clip(scaler.transform(X_test), -5.0, 5.0)
            Z_test_stressed = apply_synthetic_drift(Z_test, strength, seed)
            drift = mean_feature_ks(Z_cal, Z_test_stressed)

            test_ocsvm = -ocsvm.decision_function(Z_test_stressed).ravel()
            test_logistic = logistic.predict_proba(Z_test_stressed)[:, 1]
            test_xgb = (
                xgb_model.predict_proba(Z_test_stressed)[:, 1]
                if xgb_model is not None
                else test_logistic
            )
            model_scores = {
                "RBF-OneClassSVM": (val_ocsvm, test_ocsvm),
                "MatchedLogistic-Control": (val_logistic, test_logistic),
                "XGBoost": (val_xgb, test_xgb),
            }
            for model_name, (val_scores, test_scores) in model_scores.items():
                threshold = threshold_at_fpr(y_cal, val_scores, target_fpr=0.01)
                metrics = operational_metrics(y_test, test_scores, threshold)
                benign_count = int((y_test == 0).sum())
                alarms = int(np.sum(test_scores >= threshold))
                rows.append({
                    "seed": seed,
                    "window": int(strength * 4) + 1,
                    "drift_strength": strength,
                    "mean_feature_ks": drift,
                    "model": model_name,
                    "target_fpr": 0.01,
                    "threshold": threshold,
                    "alarm_count": alarms,
                    "alarms_per_million_flows": float(alarms * 1_000_000 / len(y_test)),
                    "false_alerts_per_million_benign": float(
                        metrics["fp"] * 1_000_000 / benign_count
                        if benign_count else 0.0
                    ),
                    "claim_status": "synthetic_backbone_stress_not_mawi",
                    **metrics,
                })
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, strength), group in results.groupby(
        ["model", "drift_strength"],
        sort=True,
    ):
        row = {
            "model": model,
            "drift_strength": strength,
            "n_runs": len(group),
            "alarm_count_median": float(group["alarm_count"].median()),
            "alarms_per_million_median": float(group["alarms_per_million_flows"].median()),
            "false_alerts_per_million_median": float(
                group["false_alerts_per_million_benign"].median()
            ),
            "false_positive_rate_median": float(
                group["false_positive_rate"].median()
            ),
            "recall_median": float(group["recall"].median()),
            "mean_feature_ks_median": float(group["mean_feature_ks"].median()),
        }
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
    detailed = args.output_dir / "direction5_mawi_stress_detailed.csv"
    summary_csv = args.output_dir / "direction5_mawi_stress_summary.csv"
    report_json = args.output_dir / "direction5_mawi_stress_summary.json"
    results.to_csv(detailed, index=False)
    summary.to_csv(summary_csv, index=False)
    report_json.write_text(json.dumps({
        "claim_status": "pure_local_synthetic_backbone_not_mawi_or_mawilab",
        "direction": 5,
        "mawi_mawilab": "not_downloaded_or_used",
        "label_status": "synthetic data labels are ground-truth simulation labels; no MAWILab detector-consensus labels",
        "dataset": str(args.data),
        "split_type": "5 seeds x 5 chronological stress windows",
        "target_fpr": 0.01,
        "summary": summary.to_dict(orient="records"),
    }, indent=2) + "\n")
    print(summary.to_string(index=False))
    print(f"Wrote {detailed}")
    print(f"Wrote {summary_csv}")


if __name__ == "__main__":
    main()
