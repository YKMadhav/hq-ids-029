"""Chronological CTU-13 multi-scenario benchmark.

Raw data is read only from datasets/raw/ctu13. Raw flows are outside git.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "datasets" / "raw" / "ctu13"
OUTPUT_DIR = REPO_ROOT / "benchmark" / "results"

SCENARIOS = {
    42: "capture20110810.binetflow",
    43: "capture20110811.binetflow",
    44: "capture20110812.binetflow",
    45: "capture20110815.binetflow",
    46: "capture20110815-2.binetflow",
    47: "capture20110815-3.binetflow",
    48: "capture20110816-2.binetflow",
    49: "capture20110816-3.binetflow",
    50: "capture20110816.binetflow",
    51: "capture20110817.binetflow",
    52: "capture20110818.binetflow",
    53: "capture20110818-2.binetflow",
    54: "capture20110819.binetflow",
}

FAMILY_SCENARIOS = {
    "Neris": {42, 43, 50},
    "Rbot": {44, 45, 51, 52},
    "Virut": {46, 54},
    "DonBot": {47},
    "Sogou": {48},
    "Murlo": {49},
    "NSIS.ay": {53},
}

NUMERIC = ["Dur", "TotPkts", "TotBytes", "SrcBytes", "sTos", "dTos"]


def scenario_path(scenario: int) -> Path:
    capture = SCENARIOS[scenario]
    primary = DATA_ROOT / f"scenario{scenario}" / capture
    if primary.exists():
        return primary
    alternate = DATA_ROOT / "extracted" / capture
    if alternate.exists():
        return alternate
    raise FileNotFoundError(primary)


def load_binary_flows(scenario: int) -> pd.DataFrame:
    path = scenario_path(scenario)
    frame = pd.read_csv(path)
    frame["timestamp"] = pd.to_datetime(frame["StartTime"], format="%Y/%m/%d %H:%M:%S.%f", errors="coerce")
    dur = pd.to_timedelta(frame["Dur"], unit="s")
    frame["completion_timestamp"] = frame["timestamp"] + dur
    frame["label"] = np.select(
        [
            frame["Label"].fillna("").astype(str).str.contains("Botnet", regex=False),
            frame["Label"].fillna("").astype(str).str.contains("Normal", regex=False),
        ],
        [1, 0],
        default=-1,
    )
    frame = frame[(frame["label"] >= 0) & frame["completion_timestamp"].notna()].copy()
    return frame.sort_values("completion_timestamp", kind="stable").reset_index(drop=True)


def split_chronological(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n = len(frame)
    fit_end = int(0.60 * n)
    cal_end = int(0.80 * n)
    fit = frame.iloc[:fit_end].copy()
    cal = frame.iloc[fit_end:cal_end].copy()
    test = frame.iloc[cal_end:].copy()
    if fit.empty or cal.empty or test.empty:
        raise ValueError("CTU-13 chronological split is empty")
    return fit, cal, test


def build_features(fit: pd.DataFrame, *frames: pd.DataFrame) -> list[np.ndarray]:
    protos = sorted(fit["Proto"].fillna("").astype(str).unique().tolist())
    protos = [proto for proto in protos if proto]
    output = []
    for frame in (fit, *frames):
        numeric = frame[NUMERIC].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)
        protocol = np.column_stack([
            frame["Proto"].fillna("").astype(str).eq(proto).astype(np.int8).to_numpy()
            for proto in protos
        ]) if protos else np.empty((len(frame), 0), dtype=np.int8)
        output.append(np.column_stack([numeric, protocol]))
    return output


def threshold_at_target_fpr(y_cal: np.ndarray, scores: np.ndarray, target_fpr: float = 0.001) -> float:
    benign = np.asarray(scores)[np.asarray(y_cal) == 0]
    if len(benign) == 0:
        raise ValueError("normal-only calibration interval is empty")
    return float(np.quantile(benign, 1.0 - target_fpr, method="higher"))


def metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    y_true = np.asarray(y_true)
    pred = np.asarray(scores) >= threshold
    tn = int(((y_true == 0) & (~pred)).sum())
    fp = int(((y_true == 0) & pred).sum())
    fn = int(((y_true == 1) & (~pred)).sum())
    tp = int(((y_true == 1) & pred).sum())
    normal = tn + fp
    attacks = tp + fn
    recall = tp / attacks if attacks else 0.0
    fpr = fp / normal if normal else 0.0
    return {
        "recall": float(recall),
        "false_positive_rate": float(fpr),
        "false_alerts_per_million_normal": float(fp * 1_000_000 / normal) if normal else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def run_future_time(seed: int = 42) -> pd.DataFrame:
    rows = []
    for scenario in range(42, 55):
        frame = load_binary_flows(scenario)
        fit, cal, test = split_chronological(frame)
        X_fit, X_cal, X_test = build_features(fit, cal, test)
        y_fit = fit["label"].to_numpy(dtype=int)
        y_cal = cal["label"].to_numpy(dtype=int)
        y_test = test["label"].to_numpy(dtype=int)

        scaler = StandardScaler().fit(X_fit)
        Z_fit, Z_cal, Z_test = scaler.transform(X_fit), scaler.transform(X_cal), scaler.transform(X_test)
        models = {}

        ocsvm = OneClassSVM(kernel="rbf", nu=0.01, gamma="scale").fit(Z_fit[y_fit == 0])
        models["RBF-OneClassSVM"] = (
            -ocsvm.decision_function(Z_cal).ravel(),
            -ocsvm.decision_function(Z_test).ravel(),
        )

        logistic = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
        logistic.fit(Z_fit, y_fit)
        models["Logistic-Control"] = (
            logistic.predict_proba(Z_cal)[:, 1],
            logistic.predict_proba(Z_test)[:, 1],
        )

        rf = RandomForestClassifier(n_estimators=100, class_weight="balanced", n_jobs=2, random_state=seed)
        rf.fit(Z_fit, y_fit)
        models["RandomForest-Control"] = (
            rf.predict_proba(Z_cal)[:, 1],
            rf.predict_proba(Z_test)[:, 1],
        )

        if XGBClassifier is not None:
            xgb = XGBClassifier(
                n_estimators=100, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                objective="binary:logistic", eval_metric="logloss",
                n_jobs=2, random_state=seed,
            )
            xgb.fit(Z_fit, y_fit)
            models["XGBoost"] = (
                xgb.predict_proba(Z_cal)[:, 1],
                xgb.predict_proba(Z_test)[:, 1],
            )

        for model, (cal_scores, test_scores) in models.items():
            if not np.any(y_cal == 0):
                continue
            threshold = threshold_at_target_fpr(y_cal, cal_scores)
            result = metrics(y_test, test_scores, threshold)
            normal_test = int((y_test == 0).sum())
            botnet_test = int((y_test == 1).sum())
            rows.append({
                "protocol": "future_time_within_scenario",
                "scenario": scenario,
                "seed": seed,
                "model": model,
                "target_fpr": 0.001,
                "threshold": threshold,
                "n_fit": len(fit),
                "n_calibration": len(cal),
                "n_test": len(test),
                "n_test_normal": normal_test,
                "n_test_botnet": botnet_test,
                "fit_end": fit["completion_timestamp"].max().isoformat(),
                "calibration_start": cal["completion_timestamp"].min().isoformat(),
                "test_start": test["completion_timestamp"].min().isoformat(),
                "test_end": test["completion_timestamp"].max().isoformat(),
                "n_binary_labeled": len(frame),
                "n_normal": int((frame["label"] == 0).sum()),
                "n_botnet": int((frame["label"] == 1).sum()),
                "claim_status": "reproducible_local_evidence",
                "label_provenance_caveat": "publisher-supplied Normal/Botnet labels; not independent ground truth",
                "model_fairness_caveat": "RBF OCSVM is Normal-only; logistic/RF/XGBoost are supervised",
                "detection_delay_status": "not_reported_without_episode_identifiers",
                **result,
            })
    return pd.DataFrame(rows)


def run_leave_one_family(seed: int = 42) -> pd.DataFrame:
    rows = []
    all_frames = {scenario: load_binary_flows(scenario) for scenario in range(42, 55)}
    for family, held_scenarios in FAMILY_SCENARIOS.items():
        train_scenarios = set(range(42, 55)) - held_scenarios
        fit_parts = [all_frames[s].iloc[:int(0.60 * len(all_frames[s]))].copy()
                     for s in sorted(train_scenarios)]
        fit = pd.concat(fit_parts, ignore_index=True)
        y_fit = fit["label"].to_numpy(dtype=int)

        for held in sorted(held_scenarios):
            held_fit, cal, test = split_chronological(all_frames[held])
            del held_fit
            X_fit, X_cal, X_test = build_features(fit, cal, test)
            y_cal = cal["label"].to_numpy(dtype=int)
            y_test = test["label"].to_numpy(dtype=int)

            scaler = StandardScaler().fit(X_fit)
            Z_fit, Z_cal, Z_test = scaler.transform(X_fit), scaler.transform(X_cal), scaler.transform(X_test)
            normal_fit = Z_fit[y_fit == 0]
            if len(normal_fit) == 0:
                continue

            models = {}
            ocsvm = OneClassSVM(kernel="rbf", nu=0.01, gamma="scale").fit(normal_fit)
            models["RBF-OneClassSVM"] = (
                -ocsvm.decision_function(Z_cal).ravel(),
                -ocsvm.decision_function(Z_test).ravel(),
            )
            logistic = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
            logistic.fit(Z_fit, y_fit)
            models["Logistic-Control"] = (
                logistic.predict_proba(Z_cal)[:, 1],
                logistic.predict_proba(Z_test)[:, 1],
            )
            rf = RandomForestClassifier(n_estimators=100, class_weight="balanced", n_jobs=2, random_state=seed)
            rf.fit(Z_fit, y_fit)
            models["RandomForest-Control"] = (
                rf.predict_proba(Z_cal)[:, 1],
                rf.predict_proba(Z_test)[:, 1],
            )

            for model, (cal_scores, test_scores) in models.items():
                threshold = threshold_at_target_fpr(y_cal, cal_scores)
                result = metrics(y_test, test_scores, threshold)
                rows.append({
                    "protocol": "leave_one_family_out",
                    "held_family": family,
                    "held_scenario": held,
                    "seed": seed,
                    "model": model,
                    "target_fpr": 0.001,
                    "threshold": threshold,
                    "n_fit": len(fit),
                    "n_calibration": len(cal),
                    "n_test": len(test),
                    "n_test_normal": int((y_test == 0).sum()),
                    "n_test_botnet": int((y_test == 1).sum()),
                    "test_start": test["completion_timestamp"].min().isoformat(),
                    "test_end": test["completion_timestamp"].max().isoformat(),
                    "claim_status": "reproducible_local_evidence",
                    "label_provenance_caveat": "publisher-supplied family/Normal/Botnet labels; no independent verification",
                    "detection_delay_status": "not_reported_without_episode_identifiers",
                    **result,
                })
    return pd.DataFrame(rows)


def run_leave_one_scenario(seed: int = 42) -> pd.DataFrame:
    rows = []
    all_frames = {scenario: load_binary_flows(scenario) for scenario in range(42, 55)}
    for held in range(42, 55):
        fit_parts = [all_frames[s].iloc[:int(0.60 * len(all_frames[s]))].copy()
                     for s in range(42, 55) if s != held]
        fit = pd.concat(fit_parts, ignore_index=True)
        y_fit = fit["label"].to_numpy(dtype=int)
        _, cal, test = split_chronological(all_frames[held])
        X_fit, X_cal, X_test = build_features(fit, cal, test)
        y_cal = cal["label"].to_numpy(dtype=int)
        y_test = test["label"].to_numpy(dtype=int)

        scaler = StandardScaler().fit(X_fit)
        Z_fit, Z_cal, Z_test = scaler.transform(X_fit), scaler.transform(X_cal), scaler.transform(X_test)
        normal_fit = Z_fit[y_fit == 0]
        if len(normal_fit) == 0:
            continue

        models = {}
        ocsvm = OneClassSVM(kernel="rbf", nu=0.01, gamma="scale").fit(normal_fit)
        models["RBF-OneClassSVM"] = (
            -ocsvm.decision_function(Z_cal).ravel(),
            -ocsvm.decision_function(Z_test).ravel(),
        )
        logistic = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
        logistic.fit(Z_fit, y_fit)
        models["Logistic-Control"] = (
            logistic.predict_proba(Z_cal)[:, 1],
            logistic.predict_proba(Z_test)[:, 1],
        )
        rf = RandomForestClassifier(n_estimators=100, class_weight="balanced", n_jobs=2, random_state=seed)
        rf.fit(Z_fit, y_fit)
        models["RandomForest-Control"] = (
            rf.predict_proba(Z_cal)[:, 1],
            rf.predict_proba(Z_test)[:, 1],
        )

        for model, (cal_scores, test_scores) in models.items():
            threshold = threshold_at_target_fpr(y_cal, cal_scores)
            result = metrics(y_test, test_scores, threshold)
            rows.append({
                "protocol": "leave_one_scenario_out",
                "held_scenario": held,
                "seed": seed,
                "model": model,
                "target_fpr": 0.001,
                "threshold": threshold,
                "n_fit": len(fit),
                "n_calibration": len(cal),
                "n_test": len(test),
                "n_test_normal": int((y_test == 0).sum()),
                "n_test_botnet": int((y_test == 1).sum()),
                "test_start": test["completion_timestamp"].min().isoformat(),
                "test_end": test["completion_timestamp"].max().isoformat(),
                "claim_status": "reproducible_local_evidence",
                "label_provenance_caveat": "publisher-supplied Normal/Botnet labels; not independent ground truth",
                "detection_delay_status": "not_reported_without_episode_identifiers",
                **result,
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--protocol",
        choices=["future_time", "leave_family", "leave_scenario", "all"],
        default="all",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    protocol_runs = []
    if args.protocol in ("future_time", "all"):
        protocol_runs.append(("future_time", run_future_time(args.seed)))
    if args.protocol in ("leave_family", "all"):
        protocol_runs.append(("leave_family", run_leave_one_family(args.seed)))
    if args.protocol in ("leave_scenario", "all"):
        protocol_runs.append(("leave_scenario", run_leave_one_scenario(args.seed)))

    for name, results in protocol_runs:
        detailed = args.output_dir / f"ctu13_13_scenarios_{name}_detailed.csv"
        summary = args.output_dir / f"ctu13_13_scenarios_{name}_summary.csv"
        report = args.output_dir / f"ctu13_13_scenarios_{name}_summary.json"
        results.to_csv(detailed, index=False)
        grouped = results.groupby("model", sort=True).agg({
            "recall": ["median", "min", "max"],
            "false_positive_rate": ["median", "min", "max"],
            "false_alerts_per_million_normal": ["median", "min", "max"],
        }).reset_index()
        grouped.columns = ["_".join(filter(None, col)).strip("_") for col in grouped.columns]
        grouped.to_csv(summary, index=False)
        report.write_text(json.dumps({
            "claim_status": "reproducible_local_evidence",
            "protocol": name,
            "seed": args.seed,
            "target_fpr": 0.001,
            "summary": grouped.to_dict(orient="records"),
        }, indent=2))
        print(detailed)
        print(summary)
        print(report)


if __name__ == "__main__":
    main()
