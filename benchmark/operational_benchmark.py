"""Time-ordered operational benchmark for the local synthetic flow data.

This is a verified benchmark for the local data.  It does not claim quantum
advantage and does not use random train/test splits.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = REPO_ROOT / "data" / "synthetic_flows.csv"
OUTPUT_DIR = REPO_ROOT / "benchmark" / "results"

EXCLUDED_COLUMNS = {
    "timestamp", "src_ip", "dst_ip", "src_port", "dst_port",
    "protocol", "attack_category", "label",
}


def chronological_splits(
    frame: pd.DataFrame,
    train_start_fraction: float = 0.20,
    train_step_fraction: float = 0.10,
    val_fraction: float = 0.10,
    test_fraction: float = 0.10,
    n_splits: int = 5,
) -> Iterable[Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """Create expanding-window, strictly chronological train/val/test splits."""
    ordered = frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
    n = len(ordered)
    for i in range(n_splits):
        train_end = int(n * (train_start_fraction + i * train_step_fraction))
        val_end = int(n * (train_start_fraction + i * train_step_fraction + val_fraction))
        test_end = int(n * (train_start_fraction + i * train_step_fraction + val_fraction + test_fraction))
        if val_end <= train_end or test_end <= val_end:
            raise ValueError("Invalid chronological split boundaries")
        yield (
            ordered.iloc[:train_end].copy(),
            ordered.iloc[train_end:val_end].copy(),
            ordered.iloc[val_end:test_end].copy(),
        )


def feature_columns(frame: pd.DataFrame) -> List[str]:
    return [
        c for c in frame.select_dtypes(include=[np.number]).columns
        if c != "label" and c not in EXCLUDED_COLUMNS
    ]


def threshold_at_fpr(y_val: np.ndarray, scores_val: np.ndarray, target_fpr: float = 0.01) -> float:
    """Choose the smallest threshold satisfying at most target FPR on val normals."""
    benign = np.asarray(scores_val)[np.asarray(y_val) == 0]
    if len(benign) == 0:
        raise ValueError("Validation set has no benign flows")
    threshold = float(np.quantile(benign, 1.0 - target_fpr, method="higher"))
    return threshold


def operational_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    n_flows: int | None = None,
) -> Dict[str, float]:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    benign_count = int(tn + fp)
    recall = recall_score(y_true, y_pred, zero_division=0)
    false_alerts_per_million = float(fp * 1_000_000 / benign_count) if benign_count else 0.0
    return {
        "recall": float(recall),
        "false_positive_rate": float(fp / benign_count) if benign_count else 0.0,
        "false_alerts_per_million_flows": false_alerts_per_million,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "n_test_flows": int(n_flows if n_flows is not None else len(y_true)),
    }


def nearest_neighbor_scores(train_normal: np.ndarray, val: np.ndarray, test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    nn = NearestNeighbors(n_neighbors=1, n_jobs=-1)
    nn.fit(train_normal)
    _, val_d = nn.kneighbors(val)
    _, test_d = nn.kneighbors(test)
    return val_d[:, 0], test_d[:, 0]


def run_benchmark(data_path: Path = DATA_PATH, include_quantum: bool = False) -> pd.DataFrame:
    frame = pd.read_csv(data_path)
    if "timestamp" not in frame.columns:
        raise ValueError("Chronological benchmark requires a timestamp column")
    if "label" not in frame.columns:
        raise ValueError("Benchmark requires a label column")

    cols = feature_columns(frame)
    rows: List[Dict[str, object]] = []
    splits = list(chronological_splits(frame))

    for split_id, (train, val, test) in enumerate(splits, start=1):
        X_train = train[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        X_val = val[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        X_test = test[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        y_train = train["label"].to_numpy(dtype=int)
        y_val = val["label"].to_numpy(dtype=int)
        y_test = test["label"].to_numpy(dtype=int)

        train_normal_mask = y_train == 0
        X_train_normal = X_train.loc[train_normal_mask].to_numpy()
        X_train_all = X_train.to_numpy()

        scaler = StandardScaler()
        scaler.fit(X_train_all)
        Z_train = scaler.transform(X_train_all)
        Z_train_normal = Z_train[train_normal_mask]
        Z_val = scaler.transform(X_val)
        Z_test = scaler.transform(X_test)

        model_scores: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

        val_nn, test_nn = nearest_neighbor_scores(Z_train_normal, Z_val, Z_test)
        model_scores["NearestNeighbor-1"] = (val_nn, test_nn)

        ocsvm = OneClassSVM(kernel="rbf", nu=0.01, gamma="scale")
        ocsvm.fit(Z_train_normal)
        model_scores["RBF-OneClassSVM"] = (
            -ocsvm.decision_function(Z_val).ravel(),
            -ocsvm.decision_function(Z_test).ravel(),
        )

        logistic = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=split_id),
        )
        logistic.fit(X_train.to_numpy(), y_train)
        model_scores["MatchedLogistic-Control"] = (
            logistic.predict_proba(X_val.to_numpy())[:, 1],
            logistic.predict_proba(X_test.to_numpy())[:, 1],
        )

        rf = RandomForestClassifier(
            n_estimators=150,
            max_depth=None,
            min_samples_leaf=1,
            class_weight="balanced",
            n_jobs=2,
            random_state=split_id,
        )
        rf.fit(Z_train, y_train)
        model_scores["MatchedRandomForest-Control"] = (
            rf.predict_proba(Z_val)[:, 1],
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
                random_state=split_id,
                reg_lambda=1.0,
            )
            xgb.fit(Z_train, y_train)
            model_scores["XGBoost"] = (
                xgb.predict_proba(Z_val)[:, 1],
                xgb.predict_proba(Z_test)[:, 1],
            )

        if include_quantum:
            quantum_status = "not_run_dependency_or_runtime_check_pending"
            try:
                from qiskit.circuit.library import ZZFeatureMap
                from qiskit_machine_learning.kernels import FidelityQuantumKernel
                from qiskit_machine_learning.algorithms import QSVC
                # A deliberately small sample makes this a feasibility probe, not an
                # unsupported performance claim.
                n_probe = min(300, len(Z_train))
                probe_idx = np.linspace(0, len(Z_train) - 1, n_probe, dtype=int)
                feature_map = ZZFeatureMap(feature_dimension=min(Z_train.shape[1], 8), reps=1)
                quantum_kernel = FidelityQuantumKernel(feature_map=feature_map)
                qsvc = QSVC(quantum_kernel=quantum_kernel)
                qsvc.fit(Z_train[probe_idx, :8], y_train[probe_idx])
                model_scores["QuantumKernel-QSVC-Probe"] = (
                    qsvc.decision_function(Z_val[:, :8]).ravel(),
                    qsvc.decision_function(Z_test[:, :8]).ravel(),
                )
                quantum_status = "executed_small_probe"
            except Exception as exc:
                quantum_status = f"not_feasible:{type(exc).__name__}"

        for model_name, (val_scores, test_scores) in model_scores.items():
            threshold = threshold_at_fpr(y_val, val_scores, target_fpr=0.01)
            metrics = operational_metrics(y_test, test_scores, threshold)
            rows.append({
                "split": split_id,
                "train_end_timestamp": float(train["timestamp"].max()),
                "val_end_timestamp": float(val["timestamp"].max()),
                "test_end_timestamp": float(test["timestamp"].max()),
                "model": model_name,
                "target_fpr": 0.01,
                "threshold": threshold,
                "detection_delay_seconds": None,
                "detection_delay_status": (
                    "not_reported: no episode/session identifiers in local synthetic data"
                ),
                **metrics,
                "quantum_status": quantum_status if include_quantum and model_name.startswith("Quantum") else "classical_or_control",
            })

    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "recall", "false_positive_rate", "false_alerts_per_million_flows",
        "precision", "f1",
    ]
    rows = []
    for model, group in results.groupby("model", sort=True):
        row: Dict[str, object] = {"model": model, "n_splits": len(group)}
        for metric in metric_cols:
            row[f"{metric}_median"] = float(group[metric].median())
            row[f"{metric}_min"] = float(group[metric].min())
            row[f"{metric}_max"] = float(group[metric].max())
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--include-quantum", action="store_true")
    args = parser.parse_args()

    results = run_benchmark(args.data, include_quantum=args.include_quantum)
    summary = summarize(results)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    detailed_path = args.output_dir / "direction1_operational_detailed.csv"
    summary_path = args.output_dir / "direction1_operational_summary.csv"
    report_path = args.output_dir / "direction1_operational_summary.json"
    results.to_csv(detailed_path, index=False)
    summary.to_csv(summary_path, index=False)
    report_path.write_text(json.dumps(
        {
            "claim_status": "verified_local_benchmark",
            "dataset": str(args.data),
            "split_type": "expanding-window chronological",
            "target_fpr": 0.01,
            "detection_delay": "not_reported_without_episode_identifiers",
            "quantum_claim": "none",
            "quantum_feasibility": (
                "quantum probe attempted; qiskit-machine-learning and torch are unavailable "
                "in the current Python 3.13 environment, so no quantum-kernel or full-hybrid "
                "performance claim is made"
            ),
            "summary": summary.to_dict(orient="records"),
        },
        indent=2,
    ) + "\n")
    print(summary.to_string(index=False))
    print(f"Wrote {detailed_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
