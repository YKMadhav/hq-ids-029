"""Small reproducible quantum-network telemetry benchmark.

Uses simulated decoy-state BB84 measurement aggregates from qadv/qkd_sim.py.
These are classical aggregate statistics, not raw quantum states or hardware
QKD measurements. The local X25519MLKEM768 .cap is a classical PQC TLS trace
and is never included as QKD telemetry.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark.operational_benchmark import operational_metrics, threshold_at_fpr
from qadv.qkd_sim import ATT, dataset

OUTPUT_DIR = REPO_ROOT / "quantum_native" / "results"


def split_train_calibration(
    X: np.ndarray,
    y: np.ndarray,
    attacks: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_idx = rng.permutation(len(X))
    cut = int(0.8 * len(train_idx))
    fit_idx, cal_idx = train_idx[:cut], train_idx[cut:]
    return (
        X[fit_idx],
        y[fit_idx],
        attacks[fit_idx],
        X[cal_idx],
        y[cal_idx],
        attacks[cal_idx],
    )


def run_benchmark(
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    n_train: int = 2000,
    n_test: int = 4000,
) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        rng = np.random.RandomState(seed)
        X_fit_full, y_fit_full, attacks_full = dataset(rng, n_train)
        X_test, y_test, test_attacks = dataset(rng, n_test)
        X_fit, y_fit, _, X_cal, y_cal, _ = split_train_calibration(
            X_fit_full,
            y_fit_full,
            attacks_full,
            seed,
        )

        scaler = StandardScaler().fit(X_fit)
        Z_fit = scaler.transform(X_fit)
        Z_cal = scaler.transform(X_cal)
        Z_test = scaler.transform(X_test)

        models = {}
        models["Logistic-Calibration"] = (
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
        )
        models["Logistic-Calibration"].fit(Z_fit, y_fit)
        models["RBF-SVM"] = SVC(
            C=10.0,
            gamma="scale",
            class_weight="balanced",
            probability=False,
        )
        models["RBF-SVM"].fit(Z_fit, y_fit)
        models["RandomForest"] = RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            n_jobs=2,
            random_state=seed,
        )
        models["RandomForest"].fit(Z_fit, y_fit)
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
            models["XGBoost"] = xgb

        def scores(model, data: np.ndarray) -> np.ndarray:
            if isinstance(model, LogisticRegression):
                return model.decision_function(data)
            if isinstance(model, SVC):
                return model.decision_function(data)
            if hasattr(model, "predict_proba"):
                return model.predict_proba(data)[:, 1]
            raise TypeError(type(model).__name__)

        for name, model in models.items():
            val_scores = scores(model, Z_cal)
            test_scores = scores(model, Z_test)
            threshold = threshold_at_fpr(y_cal, val_scores, target_fpr=0.01)
            metrics = operational_metrics(y_test, test_scores, threshold)
            rows.append({
                "seed": seed,
                "task": "T1-in-distribution",
                "held_out": "-",
                "model": name,
                "target_fpr": 0.01,
                "threshold": threshold,
                "claim_status": "simulated_quantum_network_telemetry",
                **metrics,
            })
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, group in results.groupby("model", sort=True):
        row = {"model": model, "n_runs": len(group)}
        for metric in ["recall", "false_positive_rate", "false_alerts_per_million_flows", "f1"]:
            row[f"{metric}_median"] = float(group[metric].median())
            row[f"{metric}_q25"] = float(group[metric].quantile(0.25))
            row[f"{metric}_q75"] = float(group[metric].quantile(0.75))
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    results = run_benchmark()
    summary = summarize(results)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    detailed = args.output_dir / "direction6_qkd_telemetry_detailed.csv"
    summary_csv = args.output_dir / "direction6_qkd_telemetry_summary.csv"
    report_json = args.output_dir / "direction6_qkd_telemetry_summary.json"
    results.to_csv(detailed, index=False)
    summary.to_csv(summary_csv, index=False)
    report_json.write_text(json.dumps({
        "claim_status": "simulated_quantum_network_telemetry_no_quantum_advantage_claim",
        "direction": 6,
        "data_type": "simulated decoy-state BB84 measurement aggregate statistics",
        "raw_quantum_states": "not used",
        "hardware_qkd": "not used",
        "classical_pqc_trace": "data/real_traces/salrashid123_x25519mlkem768_go.cap is excluded",
        "real_qkd_data": "not locally available; existing external-only real telemetry is not used",
        "target_fpr": 0.01,
        "summary": summary.to_dict(orient="records"),
    }, indent=2) + "\n")
    print(summary.to_string(index=False))
    print(f"Wrote {detailed}")
    print(f"Wrote {summary_csv}")


if __name__ == "__main__":
    main()
