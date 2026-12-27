"""Direction 4: chronological few-shot adaptation benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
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
from benchmark.tensor_network_benchmark import mps_features, ttn_features

DATA_PATH = REPO_ROOT / "data" / "synthetic_flows.csv"
OUTPUT_DIR = REPO_ROOT / "benchmark" / "results"


def chronological_adaptation_splits(
    frame: pd.DataFrame,
) -> list[Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    ordered = frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
    n = len(ordered)
    splits = []
    for i in range(5):
        train_end = int(n * (0.20 + i * 0.10))
        adaptation_end = int(n * (0.30 + i * 0.10))
        calibration_end = int(n * (0.40 + i * 0.10))
        test_end = int(n * (0.50 + i * 0.10))
        splits.append((
            ordered.iloc[:train_end].copy(),
            ordered.iloc[train_end:adaptation_end].copy(),
            ordered.iloc[adaptation_end:calibration_end].copy(),
            ordered.iloc[calibration_end:test_end].copy(),
        ))
    return splits


def sample_labelled_shots(
    adaptation: pd.DataFrame,
    k: int,
    seed: int,
    label_column: str = "label",
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_attack = k // 2
    n_benign = k - n_attack
    attack_pool = adaptation[adaptation[label_column] == 1]
    benign_pool = adaptation[adaptation[label_column] == 0]
    if len(attack_pool) < n_attack or len(benign_pool) < n_benign:
        raise ValueError("Not enough chronologically later labelled flows for requested shot count")
    attack_idx = rng.choice(len(attack_pool), n_attack, replace=False)
    benign_idx = rng.choice(len(benign_pool), n_benign, replace=False)
    shots = pd.concat([
        attack_pool.iloc[attack_idx],
        benign_pool.iloc[benign_idx],
    ], ignore_index=True)
    return shots


def supervised_neighbor_scores(
    train_normal: np.ndarray,
    train_attack: np.ndarray,
    val: np.ndarray,
    test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    normal_nn = NearestNeighbors(n_neighbors=1).fit(train_normal)
    if len(train_attack) == 0:
        _, val_normal = normal_nn.kneighbors(val)
        _, test_normal = normal_nn.kneighbors(test)
        return val_normal[:, 0], test_normal[:, 0]
    attack_nn = NearestNeighbors(n_neighbors=1).fit(train_attack)
    _, val_normal = normal_nn.kneighbors(val)
    _, test_normal = normal_nn.kneighbors(test)
    _, val_attack = attack_nn.kneighbors(val)
    _, test_attack = attack_nn.kneighbors(test)
    return val_normal[:, 0] - val_attack[:, 0], test_normal[:, 0] - test_attack[:, 0]


def run_benchmark(
    data_path: Path = DATA_PATH,
    shot_counts: Tuple[int, ...] = (5, 20, 50),
    seeds: Tuple[int, ...] = (42, 43, 44, 45, 46),
) -> pd.DataFrame:
    frame = pd.read_csv(data_path)
    feature_cols = [
        c for c in frame.select_dtypes(include=[np.number]).columns
        if c not in {"timestamp", "src_port", "dst_port", "protocol", "label"}
    ]
    rows = []
    for seed in seeds:
        for split_id, (train, adaptation, calibration, test) in enumerate(
            chronological_adaptation_splits(frame),
            start=1,
        ):
            X_train = train[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
            X_adapt = adaptation[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
            X_cal = calibration[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
            X_test = test[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
            y_train = train["label"].to_numpy(dtype=int)
            y_cal = calibration["label"].to_numpy(dtype=int)
            y_test = test["label"].to_numpy(dtype=int)

            scaler = StandardScaler().fit(X_train)
            Z_train = np.clip(scaler.transform(X_train), -3.0, 3.0)
            Z_cal = np.clip(scaler.transform(X_cal), -3.0, 3.0)
            Z_test = np.clip(scaler.transform(X_test), -3.0, 3.0)
            Z_train_normal = Z_train[y_train == 0]

            pca = PCA(n_components=8, random_state=seed)
            pca.fit(Z_train[y_train == 0])
            P_train = np.clip(pca.transform(Z_train), -3.0, 3.0) / 3.0
            P_cal = np.clip(pca.transform(Z_cal), -3.0, 3.0) / 3.0
            P_test = np.clip(pca.transform(Z_test), -3.0, 3.0) / 3.0

            base_ocsvm = OneClassSVM(kernel="rbf", nu=0.01, gamma="scale")
            base_ocsvm.fit(Z_train[y_train == 0])
            base_scores_cal = -base_ocsvm.decision_function(Z_cal).ravel()
            base_scores_test = -base_ocsvm.decision_function(Z_test).ravel()

            for k in shot_counts:
                shots = sample_labelled_shots(adaptation, k=k, seed=seed + split_id)
                X_shots = shots[feature_cols].to_numpy()
                y_shots = shots["label"].to_numpy(dtype=int)
                Z_shots = np.clip(scaler.transform(X_shots), -3.0, 3.0)
                Z_adapt_train = np.vstack([Z_train, Z_shots])
                y_adapt_train = np.concatenate([y_train, y_shots])

                train_normal = Z_adapt_train[y_adapt_train == 0]
                train_attack = Z_adapt_train[y_adapt_train == 1]
                val_nn, test_nn = supervised_neighbor_scores(
                    train_normal,
                    train_attack,
                    Z_cal,
                    Z_test,
                )

                ocsvm_few = OneClassSVM(kernel="rbf", nu=0.01, gamma="scale")
                ocsvm_few.fit(train_normal)
                val_ocsvm_few = -ocsvm_few.decision_function(Z_cal).ravel()
                test_ocsvm_few = -ocsvm_few.decision_function(Z_test).ravel()
                # A few attack labels add a small RBF-neighbor calibration term.
                attack_nn = NearestNeighbors(n_neighbors=1).fit(train_attack)
                _, val_attack_distance = attack_nn.kneighbors(Z_cal)
                _, test_attack_distance = attack_nn.kneighbors(Z_test)
                scale = max(float(np.median(
                    NearestNeighbors(n_neighbors=1).fit(train_normal).kneighbors(Z_cal)[0]
                ) + 1e-12), 1e-12)
                val_ocsvm_few = val_ocsvm_few + np.exp(-val_attack_distance[:, 0] / scale)
                test_ocsvm_few = test_ocsvm_few + np.exp(-test_attack_distance[:, 0] / scale)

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
                    xgb_model.fit(Z_adapt_train, y_adapt_train)

                P_shots = np.clip(pca.transform(Z_shots), -3.0, 3.0) / 3.0
                P_adapt_train = np.vstack([P_train, P_shots])
                y_adapt_train_pca = y_adapt_train

                mps_model = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                )
                mps_model.fit(mps_features(P_adapt_train, seed=seed), y_adapt_train_pca)
                ttn_model = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                )
                ttn_model.fit(ttn_features(P_adapt_train, seed=seed), y_adapt_train_pca)

                model_scores: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
                    "NearestNeighbor-FewShot": (val_nn, test_nn),
                    "RBF-OneClassSVM": (base_scores_cal, base_scores_test),
                    "RBF-OneClassSVM-FewShot": (val_ocsvm_few, test_ocsvm_few),
                }
                if xgb_model is not None:
                    model_scores["XGBoost-FewShot"] = (
                        xgb_model.predict_proba(Z_cal)[:, 1],
                        xgb_model.predict_proba(Z_test)[:, 1],
                    )
                model_scores["ContinuousMPS-FewShot"] = (
                    mps_model.predict_proba(mps_features(P_cal, seed=seed))[:, 1],
                    mps_model.predict_proba(mps_features(P_test, seed=seed))[:, 1],
                )
                model_scores["ContinuousTTN-FewShot"] = (
                    ttn_model.predict_proba(ttn_features(P_cal, seed=seed))[:, 1],
                    ttn_model.predict_proba(ttn_features(P_test, seed=seed))[:, 1],
                )

                for model_name, (val_scores, test_scores) in model_scores.items():
                    threshold = threshold_at_fpr(y_cal, val_scores, target_fpr=0.01)
                    metrics = operational_metrics(y_test, test_scores, threshold)
                    rows.append({
                        "seed": seed,
                        "split": split_id,
                        "shots": k,
                        "model": model_name,
                        "target_fpr": 0.01,
                        "threshold": threshold,
                        "claim_status": "exploratory_local_fewshot",
                        **metrics,
                    })
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metric_cols = ["recall", "false_positive_rate", "false_alerts_per_million_flows", "f1"]
    for (shots, model), group in results.groupby(["shots", "model"], sort=True):
        row: Dict[str, object] = {"shots": shots, "model": model, "n_runs": len(group)}
        for metric in metric_cols:
            values = group[metric].to_numpy()
            row[f"{metric}_median"] = float(np.median(values))
            row[f"{metric}_q25"] = float(np.quantile(values, 0.25))
            row[f"{metric}_q75"] = float(np.quantile(values, 0.75))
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
    detailed = args.output_dir / "direction4_fewshot_detailed.csv"
    summary_csv = args.output_dir / "direction4_fewshot_summary.csv"
    report_json = args.output_dir / "direction4_fewshot_summary.json"
    results.to_csv(detailed, index=False)
    summary.to_csv(summary_csv, index=False)
    report_json.write_text(json.dumps({
        "claim_status": "exploratory_local_benchmark",
        "direction": 4,
        "dataset": str(args.data),
        "split_type": "5 seeds x 5 chronological adaptation/calibration/test windows",
        "shot_counts": [5, 20, 50],
        "target_fpr": 0.01,
        "quantum_status": "continuous MPS/TTN are quantum-inspired controls; no quantum advantage claimed",
        "summary": summary.to_dict(orient="records"),
    }, indent=2) + "\n")
    print(summary.to_string(index=False))
    print(f"Wrote {detailed}")
    print(f"Wrote {summary_csv}")


if __name__ == "__main__":
    main()
