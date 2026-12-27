"""Direction 3: continuous-input tensor-network features vs the binned model.

This exploratory benchmark uses the local synthetic flow file only.  It does
not claim quantum advantage.  The MPS/TTN variants are random, continuous-input
tensor feature maps; the comparator is a histogram/binned benign-density model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark.operational_benchmark import (
    chronological_splits,
    operational_metrics,
    threshold_at_fpr,
)


DATA_PATH = REPO_ROOT / "data" / "synthetic_flows.csv"
OUTPUT_DIR = REPO_ROOT / "benchmark" / "results"


def random_feature_leaf(x: np.ndarray) -> np.ndarray:
    """Continuous angle feature on each leaf: [cos(pi*x/2), sin(pi*x/2)]."""
    x = np.clip(x, -1.0, 1.0)
    return np.stack([np.cos(np.pi * x / 2.0), np.sin(np.pi * x / 2.0)], axis=-1)


def mps_features(x: np.ndarray, seed: int, bond: int = 4) -> np.ndarray:
    """Random continuous-input MPS feature vector via sequential contractions."""
    rng = np.random.default_rng(seed)
    leaves = random_feature_leaf(x)
    state = leaves[:, 0, :]
    left_dim = 2
    for i in range(1, leaves.shape[1]):
        tensor = rng.normal(0.0, 1.0 / np.sqrt(left_dim * 2), (left_dim, 2, bond))
        joined = state[:, :, None] * leaves[:, i, None, :]
        joined = joined.reshape(joined.shape[0], left_dim * 2)
        state = joined @ tensor.reshape(left_dim * 2, bond)
        state = np.tanh(state)
        left_dim = bond
    state = state.reshape(state.shape[0], -1)
    return state[:, :8]


def ttn_features(x: np.ndarray, seed: int, bond: int = 4) -> np.ndarray:
    """Random continuous-input TTN feature vector via balanced contractions."""
    rng = np.random.default_rng(seed)
    nodes = [random_feature_leaf(x[:, i:i + 1])[:, 0, :] for i in range(x.shape[1])]
    dims = [2] * len(nodes)
    while len(nodes) > 1:
        paired = []
        new_dims = []
        for i in range(0, len(nodes), 2):
            if i + 1 == len(nodes):
                paired.append(nodes[i])
                new_dims.append(dims[i])
                continue
            left, right = nodes[i], nodes[i + 1]
            ld, rd = dims[i], dims[i + 1]
            tensor = rng.normal(
                0.0,
                1.0 / np.sqrt(ld * rd),
                (ld * rd, bond),
            )
            joined = (left[:, :, None] * right[:, None, :]).reshape(left.shape[0], ld * rd)
            merged = np.tanh(joined @ tensor)
            paired.append(merged)
            new_dims.append(bond)
        nodes, dims = paired, new_dims
    return nodes[0][:, :8]


def binned_benign_density_scores(
    train_normal: np.ndarray,
    val: np.ndarray,
    test: np.ndarray,
    n_bins: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Negative histogram log-likelihood for the existing binned-style baseline."""
    mins = train_normal.min(axis=0)
    maxs = train_normal.max(axis=0)
    widths = np.maximum(maxs - mins, 1e-12)
    def score(data: np.ndarray) -> np.ndarray:
        log_prob = np.zeros(len(data), dtype=float)
        for j in range(train_normal.shape[1]):
            index = np.floor((train_normal[:, j] - mins[j]) / widths[j] * n_bins).astype(int)
            index = np.clip(index, 0, n_bins - 1)
            hist = np.bincount(index, minlength=n_bins).astype(float)
            hist = (hist + 1.0) / (hist.sum() + n_bins)
            test_index = np.floor((data[:, j] - mins[j]) / widths[j] * n_bins).astype(int)
            test_index = np.clip(test_index, 0, n_bins - 1)
            log_prob += np.log(hist[test_index])
        return -log_prob
    return score(val), score(test)


def run_benchmark(data_path: Path = DATA_PATH) -> pd.DataFrame:
    frame = pd.read_csv(data_path)
    feature_cols = [
        c for c in frame.select_dtypes(include=[np.number]).columns
        if c not in {"timestamp", "src_port", "dst_port", "protocol", "label"}
    ]
    rows = []
    for split_id, (train, val, test) in enumerate(chronological_splits(frame), start=1):
        X_train = train[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
        X_val = val[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
        X_test = test[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
        y_train = train["label"].to_numpy(dtype=int)
        y_val = val["label"].to_numpy(dtype=int)
        y_test = test["label"].to_numpy(dtype=int)
        train_normal = X_train[y_train == 0]

        scaler = StandardScaler().fit(X_train)
        Z_train = np.clip(scaler.transform(X_train), -3.0, 3.0)
        Z_val = np.clip(scaler.transform(X_val), -3.0, 3.0)
        Z_test = np.clip(scaler.transform(X_test), -3.0, 3.0)
        Z_train_normal = Z_train[y_train == 0]

        pca = PCA(n_components=8, random_state=split_id)
        pca.fit(Z_train_normal)
        P_train = np.clip(pca.transform(Z_train), -3.0, 3.0)
        P_val = np.clip(pca.transform(Z_val), -3.0, 3.0)
        P_test = np.clip(pca.transform(Z_test), -3.0, 3.0)
        P_train /= 3.0
        P_val /= 3.0
        P_test /= 3.0

        val_mps = mps_features(P_val, seed=split_id)
        test_mps = mps_features(P_test, seed=split_id)
        val_ttn = ttn_features(P_val, seed=split_id)
        test_ttn = ttn_features(P_test, seed=split_id)

        mps_model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=split_id,
            ),
        )
        mps_model.fit(mps_features(P_train, seed=split_id), y_train)
        ttn_model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=split_id,
            ),
        )
        ttn_model.fit(ttn_features(P_train, seed=split_id), y_train)

        val_binned, test_binned = binned_benign_density_scores(
            P_train[y_train == 0],
            P_val,
            P_test,
            n_bins=8,
        )

        ocsvm = OneClassSVM(kernel="rbf", nu=0.01, gamma="scale")
        ocsvm.fit(Z_train_normal)
        rf = RandomForestClassifier(
            n_estimators=150,
            class_weight="balanced",
            n_jobs=2,
            random_state=split_id,
        )
        rf.fit(Z_train, y_train)

        model_scores: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
            "ContinuousMPS-Logistic": (
                mps_model.predict_proba(val_mps)[:, 1],
                mps_model.predict_proba(test_mps)[:, 1],
            ),
            "ContinuousTTN-Logistic": (
                ttn_model.predict_proba(val_ttn)[:, 1],
                ttn_model.predict_proba(test_ttn)[:, 1],
            ),
            "BinnedBenignHistogram": (val_binned, test_binned),
            "RBF-OneClassSVM": (
                -ocsvm.decision_function(Z_val).ravel(),
                -ocsvm.decision_function(Z_test).ravel(),
            ),
            "RandomForest-Control": (
                rf.predict_proba(Z_val)[:, 1],
                rf.predict_proba(Z_test)[:, 1],
            ),
        }
        for model_name, (val_scores, test_scores) in model_scores.items():
            threshold = threshold_at_fpr(y_val, val_scores, target_fpr=0.01)
            metrics = operational_metrics(y_test, test_scores, threshold)
            rows.append({
                "split": split_id,
                "model": model_name,
                "target_fpr": 0.01,
                "threshold": threshold,
                "claim_status": "exploratory_tensor_network",
                **metrics,
            })
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    metric_cols = ["recall", "false_positive_rate", "false_alerts_per_million_flows", "f1"]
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
    args = parser.parse_args()
    results = run_benchmark(args.data)
    summary = summarize(results)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    detailed = args.output_dir / "direction3_tensor_network_detailed.csv"
    summary_csv = args.output_dir / "direction3_tensor_network_summary.csv"
    report_json = args.output_dir / "direction3_tensor_network_summary.json"
    results.to_csv(detailed, index=False)
    summary.to_csv(summary_csv, index=False)
    report_json.write_text(json.dumps({
        "claim_status": "exploratory_local_benchmark",
        "direction": 3,
        "dataset": str(args.data),
        "split_type": "expanding-window chronological",
        "target_fpr": 0.01,
        "models": {
            "continuous_mps": "random continuous-angle MPS feature map plus logistic head",
            "continuous_ttn": "random continuous-angle TTN feature map plus logistic head",
            "binned_control": "8-bin benign histogram on PCA components",
        },
        "quantum_status": "quantum-inspired only; no hardware or quantum circuit execution",
        "summary": summary.to_dict(orient="records"),
    }, indent=2) + "\n")
    print(summary.to_string(index=False))
    print(f"Wrote {detailed}")
    print(f"Wrote {summary_csv}")


if __name__ == "__main__":
    main()
