"""Compute-bounded CTU-13 family- and scenario-held-out evaluations.

Only the 13 capture files extracted from the locally staged publisher archive
are used here. Existing future-time result artifacts are left untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - the missing model is reported in output
    XGBClassifier = None

from benchmark.ctu13_multi_scenario_benchmark import (
    DATA_ROOT,
    FAMILY_SCENARIOS,
    NUMERIC,
    OUTPUT_DIR,
    REPO_ROOT,
    SCENARIOS,
)

INPUT_MANIFEST = REPO_ROOT / "data" / "ctu13_archive_manifest.json"
ARCHIVE_PATH = DATA_ROOT / "CTU-13-Dataset.tar.bz2"
CHUNK_BYTES = 8 * 1024 * 1024
TARGET_FPR = 0.001
PASS_FPR = 0.002
PASS_SCENARIOS = 11
SUPERVISED_FIT_CAP = 500_000
OCSVM_NORMAL_CAP = 5_000
RF_TREE_SAMPLE_CAP = 100_000
ALPHA = 0.05
RAW_COLUMNS = ["StartTime", *NUMERIC, "Proto", "Label"]

SCENARIO_FAMILY = {
    scenario: family
    for family, scenarios in FAMILY_SCENARIOS.items()
    for scenario in scenarios
}


@dataclass
class ScenarioFlows:
    scenario: int
    numeric: np.ndarray
    proto_codes: np.ndarray
    proto_levels: tuple[str, ...]
    labels: np.ndarray
    completion_ns: np.ndarray
    raw_rows: int
    excluded_rows: int

    @property
    def n_rows(self) -> int:
        return len(self.labels)


def archive_scenario_path(scenario: int) -> Path:
    """Resolve only to the explicitly selected full-archive extraction."""
    path = DATA_ROOT / "extracted" / SCENARIOS[scenario]
    if not path.is_file():
        raise FileNotFoundError(
            f"archive capture for scenario {scenario} is missing: {path}"
        )
    return path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def verify_input_manifest() -> tuple[dict[str, object], str]:
    manifest_bytes = INPUT_MANIFEST.read_bytes()
    manifest = json.loads(manifest_bytes)
    archive = manifest["archive"]
    expected_archive_path = ARCHIVE_PATH.relative_to(REPO_ROOT).as_posix()
    if archive["path"] != expected_archive_path:
        raise ValueError(f"unexpected source archive path in {INPUT_MANIFEST}")
    captures = {int(entry["scenario"]): entry for entry in manifest["captures"]}
    if set(captures) != set(range(42, 55)):
        raise ValueError(f"input manifest must contain scenarios 42 through 54: {INPUT_MANIFEST}")
    archive_path = REPO_ROOT / archive["path"]
    if archive_path.stat().st_size != archive["size_bytes"]:
        raise ValueError(f"staged archive size differs from manifest: {archive_path}")
    if sha256_file(archive_path) != archive["sha256"]:
        raise ValueError(f"staged archive SHA-256 differs from manifest: {archive_path}")
    for scenario, filename in SCENARIOS.items():
        entry = captures[scenario]
        expected_path = archive_scenario_path(scenario).relative_to(REPO_ROOT).as_posix()
        if entry["path"] != expected_path or entry["capture"] != filename:
            raise ValueError(f"unexpected archive capture mapping for scenario {scenario}")
        capture = REPO_ROOT / entry["path"]
        if capture.stat().st_size != entry["size_bytes"]:
            raise ValueError(f"archive capture size differs from manifest: {capture}")
        if sha256_file(capture) != entry["sha256"]:
            raise ValueError(f"archive capture SHA-256 differs from manifest: {capture}")
    return manifest, hashlib.sha256(manifest_bytes).hexdigest()


def load_archive_scenario(scenario: int) -> ScenarioFlows:
    """Load one capture, retain binary labels, and store compact sorted arrays."""
    path = archive_scenario_path(scenario)
    frame = pd.read_csv(
        path,
        usecols=RAW_COLUMNS,
        low_memory=False,
        dtype={"Proto": "string", "Label": "string"},
    )
    raw_rows = len(frame)
    label_text = frame["Label"].fillna("").astype(str)
    labels = np.select(
        [
            label_text.str.contains("Botnet", regex=False).to_numpy(),
            label_text.str.contains("Normal", regex=False).to_numpy(),
        ],
        [1, 0],
        default=-1,
    ).astype(np.int8)
    start = pd.to_datetime(
        frame["StartTime"],
        format="%Y/%m/%d %H:%M:%S.%f",
        errors="coerce",
    )
    duration = pd.to_numeric(frame["Dur"], errors="coerce")
    completion = start + pd.to_timedelta(duration, unit="s")
    valid = (labels >= 0) & completion.notna().to_numpy()
    excluded_rows = raw_rows - int(valid.sum())

    frame = frame.loc[valid, ["Dur", "TotPkts", "TotBytes", "SrcBytes", "sTos", "dTos", "Proto"]].copy()
    frame["completion_ns"] = completion.loc[valid].astype("int64").to_numpy()
    frame["label"] = labels[valid]
    frame.sort_values("completion_ns", kind="stable", inplace=True, ignore_index=True)

    numeric = (
        frame[NUMERIC]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .to_numpy(dtype=np.float32, copy=True)
    )
    protocols = pd.Categorical(frame["Proto"].fillna("").astype(str))
    proto_codes = protocols.codes.astype(np.int16, copy=True)
    proto_levels = tuple(str(value) for value in protocols.categories)
    y = frame["label"].to_numpy(dtype=np.uint8, copy=True)
    completion_ns = frame["completion_ns"].to_numpy(dtype=np.int64, copy=True)
    del frame, protocols, start, duration, completion, labels, valid
    return ScenarioFlows(
        scenario=scenario,
        numeric=numeric,
        proto_codes=proto_codes,
        proto_levels=proto_levels,
        labels=y,
        completion_ns=completion_ns,
        raw_rows=raw_rows,
        excluded_rows=excluded_rows,
    )


def chronological_cut_indices(
    completion_ns: np.ndarray, fit_fraction: float = 0.60, calibration_fraction: float = 0.20
) -> tuple[int, int]:
    """Choose nearest fraction boundaries without splitting equal timestamps."""
    timestamps = np.asarray(completion_ns, dtype=np.int64)
    n_rows = len(timestamps)
    if n_rows < 3 or np.any(timestamps[1:] < timestamps[:-1]):
        raise ValueError("timestamps must be sorted and provide at least three rows")
    group_ends = np.flatnonzero(timestamps[1:] > timestamps[:-1]) + 1
    boundaries = np.concatenate(([0], group_ends, [n_rows]))
    candidates = boundaries[(boundaries > 0) & (boundaries < n_rows)]
    if len(candidates) < 2:
        raise ValueError("timestamp groups cannot form three non-empty partitions")

    fit_target = int(fit_fraction * n_rows)
    fit_end = int(min(candidates, key=lambda value: (abs(int(value) - fit_target), int(value))))
    later = candidates[candidates > fit_end]
    if len(later) == 0:
        raise ValueError("timestamp groups cannot form three non-empty partitions")
    calibration_target = int((fit_fraction + calibration_fraction) * n_rows)
    calibration_end = int(
        min(later, key=lambda value: (abs(int(value) - calibration_target), int(value)))
    )
    return fit_end, calibration_end


def split_chronological(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    timestamps = pd.to_datetime(frame["completion_timestamp"]).astype("int64").to_numpy()
    fit_end, calibration_end = chronological_cut_indices(timestamps)
    return frame.iloc[:fit_end].copy(), frame.iloc[fit_end:calibration_end].copy(), frame.iloc[calibration_end:].copy()


def fit_slices(data: ScenarioFlows) -> tuple[slice, slice, slice]:
    fit_end, calibration_end = chronological_cut_indices(data.completion_ns)
    return slice(0, fit_end), slice(fit_end, calibration_end), slice(calibration_end, data.n_rows)


def fitted_protocol_levels(
    training_parts: list[tuple[ScenarioFlows, slice]],
) -> tuple[str, ...]:
    observed: set[str] = set()
    for data, fit_part in training_parts:
        local_codes = np.unique(data.proto_codes[fit_part])
        observed.update(data.proto_levels[int(code)] for code in local_codes if code >= 0)
    return tuple(sorted(observed))


def design_matrix(
    data: ScenarioFlows, rows: slice | np.ndarray, protocol_levels: tuple[str, ...]
) -> np.ndarray:
    """Encode protocols using only the vocabulary supplied from fit rows."""
    numeric = data.numeric[rows]
    codes = data.proto_codes[rows]
    level_index = {level: index for index, level in enumerate(protocol_levels)}
    one_hot = np.zeros((len(codes), len(protocol_levels)), dtype=np.float32)
    for local_code, level in enumerate(data.proto_levels):
        target_code = level_index.get(level)
        if target_code is not None:
            one_hot[codes == local_code, target_code] = 1.0
    return np.concatenate((numeric, one_hot), axis=1)


def stratified_sample_indices(
    group_codes: np.ndarray, limit: int, seed: int
) -> np.ndarray:
    """Proportionally sample groups with deterministic largest-remainder quotas."""
    groups = np.asarray(group_codes)
    if limit <= 0:
        raise ValueError("sample limit must be positive")
    n_rows = len(groups)
    if n_rows <= limit:
        return np.arange(n_rows, dtype=np.int64)

    unique, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    exact = counts * (limit / n_rows)
    quotas = np.floor(exact).astype(np.int64)
    remainder = limit - int(quotas.sum())
    order = np.argsort(-(exact - quotas), kind="stable")
    for group_index in order:
        if remainder == 0:
            break
        if quotas[group_index] < counts[group_index]:
            quotas[group_index] += 1
            remainder -= 1

    rng = np.random.default_rng(seed)
    chosen: list[np.ndarray] = []
    for group_index, group in enumerate(unique):
        quota = int(quotas[group_index])
        if quota == 0:
            continue
        members = np.flatnonzero(inverse == group_index)
        chosen.append(rng.choice(members, size=quota, replace=False))
    return np.sort(np.concatenate(chosen)).astype(np.int64, copy=False)


def threshold_at_target_fpr(
    y_calibration: np.ndarray, scores: np.ndarray, target_fpr: float = TARGET_FPR
) -> float:
    benign = np.asarray(scores)[np.asarray(y_calibration) == 0]
    if benign.size == 0:
        raise ValueError("normal-only calibration interval is empty")
    return float(np.quantile(benign, 1.0 - target_fpr, method="higher"))


def exact_binomial_interval(successes: int, trials: int, alpha: float = ALPHA) -> tuple[float, float]:
    if trials <= 0 or successes < 0 or successes > trials:
        raise ValueError("binomial counts must satisfy 0 <= successes <= trials")
    lower = 0.0 if successes == 0 else float(beta.ppf(alpha / 2, successes, trials - successes + 1))
    upper = 1.0 if successes == trials else float(beta.ppf(1 - alpha / 2, successes + 1, trials - successes))
    return lower, upper


def operating_metrics(
    y_true: np.ndarray, scores: np.ndarray, threshold: float
) -> dict[str, float | int | None]:
    y = np.asarray(y_true, dtype=np.uint8)
    predicted = np.asarray(scores) >= threshold
    tn = int(np.count_nonzero((y == 0) & ~predicted))
    fp = int(np.count_nonzero((y == 0) & predicted))
    fn = int(np.count_nonzero((y == 1) & ~predicted))
    tp = int(np.count_nonzero((y == 1) & predicted))
    normal = tn + fp
    botnet = tp + fn
    fpr = fp / normal
    recall = tp / botnet if botnet else None
    fpr_low, fpr_high = exact_binomial_interval(fp, normal)
    recall_low, recall_high = exact_binomial_interval(tp, botnet) if botnet else (None, None)
    total = normal + botnet
    return {
        "recall": recall,
        "recall_ci95_low": recall_low,
        "recall_ci95_high": recall_high,
        "false_positive_rate": fpr,
        "fpr_ci95_low": fpr_low,
        "fpr_ci95_high": fpr_high,
        "false_alerts_per_million_normal": fp * 1_000_000 / normal,
        "false_alerts_per_million_test_flows": fp * 1_000_000 / total,
        "precision": tp / (tp + fp) if tp + fp else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def _fit_matrix(
    training_parts: list[tuple[ScenarioFlows, slice]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler, tuple[str, ...]]:
    vocabulary = fitted_protocol_levels(training_parts)
    scaler = StandardScaler()
    for data, rows in training_parts:
        scaler.partial_fit(design_matrix(data, rows, vocabulary))

    features: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    groups: list[np.ndarray] = []
    for data, rows in training_parts:
        features.append(scaler.transform(design_matrix(data, rows, vocabulary)).astype(np.float32, copy=False))
        labels.append(data.labels[rows])
        groups.append(np.full(len(data.labels[rows]), data.scenario, dtype=np.int16) * 2 + data.labels[rows])
    X_full = np.concatenate(features, axis=0)
    y_full = np.concatenate(labels)
    group_codes = np.concatenate(groups)
    return X_full, y_full, group_codes, scaler, vocabulary


def fit_models(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    group_codes: np.ndarray,
    seed: int,
    supervised: np.ndarray,
) -> tuple[dict[str, object], dict[str, int], dict[str, dict[str, int]], dict[str, float]]:
    models: dict[str, object] = {}
    model_rows: dict[str, int] = {}
    model_class_counts: dict[str, dict[str, int]] = {}
    fit_seconds: dict[str, float] = {}
    y_supervised = y_fit[supervised]
    if len(np.unique(y_supervised)) != 2:
        raise ValueError("supervised training sample must contain Normal and Botnet rows")
    supervised_counts = {
        "normal": int(np.count_nonzero(y_supervised == 0)),
        "botnet": int(np.count_nonzero(y_supervised == 1)),
    }

    fit_started = time.perf_counter()
    logistic = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
    logistic.fit(X_fit[supervised], y_supervised)
    models["Logistic-Control"] = logistic
    model_rows["Logistic-Control"] = len(supervised)
    model_class_counts["Logistic-Control"] = supervised_counts
    fit_seconds["Logistic-Control"] = time.perf_counter() - fit_started

    fit_started = time.perf_counter()
    rf = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        n_jobs=2,
        random_state=seed,
        max_samples=min(RF_TREE_SAMPLE_CAP, len(supervised)),
    )
    rf.fit(X_fit[supervised], y_supervised)
    models["RandomForest-Control"] = rf
    model_rows["RandomForest-Control"] = len(supervised)
    model_class_counts["RandomForest-Control"] = supervised_counts
    fit_seconds["RandomForest-Control"] = time.perf_counter() - fit_started

    if XGBClassifier is not None:
        fit_started = time.perf_counter()
        xgb = XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            max_bin=64,
            n_jobs=2,
            random_state=seed,
        )
        xgb.fit(X_fit[supervised], y_supervised)
        models["XGBoost"] = xgb
        model_rows["XGBoost"] = len(supervised)
        model_class_counts["XGBoost"] = supervised_counts
        fit_seconds["XGBoost"] = time.perf_counter() - fit_started

    normals = np.flatnonzero(y_fit == 0)
    normal_groups = group_codes[normals] // 2
    ocsvm_sample = stratified_sample_indices(normal_groups, OCSVM_NORMAL_CAP, seed)
    normal_rows = normals[ocsvm_sample]
    fit_started = time.perf_counter()
    nearest = NearestNeighbors(n_neighbors=1, algorithm="auto", n_jobs=2)
    nearest.fit(X_fit[normal_rows])
    models["1-NN-Normal-Distance"] = nearest
    model_rows["1-NN-Normal-Distance"] = len(normal_rows)
    model_class_counts["1-NN-Normal-Distance"] = {"normal": len(normal_rows), "botnet": 0}
    fit_seconds["1-NN-Normal-Distance"] = time.perf_counter() - fit_started

    fit_started = time.perf_counter()
    ocsvm = OneClassSVM(kernel="rbf", nu=0.01, gamma="scale")
    ocsvm.fit(X_fit[normal_rows])
    models["RBF-OneClassSVM"] = ocsvm
    model_rows["RBF-OneClassSVM"] = len(normal_rows)
    model_class_counts["RBF-OneClassSVM"] = {"normal": len(normal_rows), "botnet": 0}
    fit_seconds["RBF-OneClassSVM"] = time.perf_counter() - fit_started
    return models, model_rows, model_class_counts, fit_seconds


def holdout_folds(protocol: str) -> list[tuple[str, list[int], list[int]]]:
    if protocol == "leave_family":
        folds = [
            (family, sorted(held), sorted(set(range(42, 55)) - set(held)))
            for family, held in FAMILY_SCENARIOS.items()
        ]
    elif protocol == "leave_scenario":
        folds = [
            (SCENARIO_FAMILY[held], [held], sorted(set(range(42, 55)) - {held}))
            for held in range(42, 55)
        ]
    else:
        raise ValueError(f"unsupported holdout protocol: {protocol}")
    return folds


def model_scores(
    model_name: str, model: object, features: np.ndarray
) -> np.ndarray:
    if model_name == "RBF-OneClassSVM":
        return -model.decision_function(features).ravel()
    if model_name == "1-NN-Normal-Distance":
        return model.kneighbors(features, return_distance=True)[0][:, 0]
    return model.predict_proba(features)[:, 1]


def _split_metadata(data: ScenarioFlows, parts: tuple[slice, slice, slice]) -> dict[str, object]:
    fit_part, calibration_part, test_part = parts
    def iso_at(index: int) -> str:
        return pd.Timestamp(int(data.completion_ns[index]), unit="ns").isoformat()
    return {
        "target_fit_rows": fit_part.stop,
        "fit_fraction_realized": (fit_part.stop - fit_part.start) / data.n_rows,
        "fit_start": iso_at(fit_part.start),
        "fit_end": iso_at(fit_part.stop - 1),
        "n_calibration_period": calibration_part.stop - calibration_part.start,
        "calibration_fraction_realized": (
            calibration_part.stop - calibration_part.start
        ) / data.n_rows,
        "calibration_start": iso_at(calibration_part.start),
        "calibration_end": iso_at(calibration_part.stop - 1),
        "n_test_period": test_part.stop - test_part.start,
        "test_fraction_realized": (test_part.stop - test_part.start) / data.n_rows,
        "test_start": iso_at(test_part.start),
        "test_end": iso_at(test_part.stop - 1),
    }


def _evaluate_scenario(
    protocol: str,
    data: ScenarioFlows,
    parts: tuple[slice, slice, slice],
    models: dict[str, object],
    fit_counts: dict[str, int],
    fit_class_counts: dict[str, dict[str, int]],
    fit_seconds: dict[str, float],
    scaler: StandardScaler,
    vocabulary: tuple[str, ...],
    train_scenarios: list[int],
    training_split_manifest: str,
    family: str,
    seed: int,
    n_fit_pool: int,
    n_fit_pool_normal: int,
    n_fit_pool_botnet: int,
) -> list[dict[str, object]]:
    _, calibration_part, test_part = parts
    y_cal = data.labels[calibration_part]
    y_test = data.labels[test_part]
    X_cal = scaler.transform(design_matrix(data, calibration_part, vocabulary)).astype(np.float32, copy=False)
    X_test = scaler.transform(design_matrix(data, test_part, vocabulary)).astype(np.float32, copy=False)
    rows: list[dict[str, object]] = []
    split = _split_metadata(data, parts)
    n_cal_normals = int(np.count_nonzero(y_cal == 0))
    normal_test = int(np.count_nonzero(y_test == 0))
    botnet_test = int(np.count_nonzero(y_test == 1))

    for name, model in models.items():
        if n_cal_normals == 0 or normal_test == 0:
            rows.append({
                "protocol": protocol,
                "scenario": data.scenario,
                "held_scenario": data.scenario,
                "held_family": family,
                "seed": seed,
                "model": name,
                "status": "unscorable",
                "target_fpr": TARGET_FPR,
                "pass_fpr_limit": PASS_FPR,
                "n_fit_pool": n_fit_pool,
                "n_fit_model": fit_counts[name],
                "n_fit_model_normal": fit_class_counts[name]["normal"],
                "n_fit_model_botnet": fit_class_counts[name]["botnet"],
                "n_fit_pool_normal": n_fit_pool_normal,
                "n_fit_pool_botnet": n_fit_pool_botnet,
                "n_calibration": len(y_cal),
                "n_calibration_normal": n_cal_normals,
                "n_calibration_botnet": int(np.count_nonzero(y_cal == 1)),
                "n_test": len(y_test),
                "n_test_normal": normal_test,
                "n_test_botnet": botnet_test,
                "n_raw_scenario": data.raw_rows,
                "n_excluded": data.excluded_rows,
                "n_binary_labeled": data.n_rows,
                "n_normal": int(np.count_nonzero(data.labels == 0)),
                "n_botnet": int(np.count_nonzero(data.labels == 1)),
                "normal_prevalence": float(np.mean(data.labels == 0)),
                "botnet_prevalence": float(np.mean(data.labels)),
                "fit_scenarios": ",".join(map(str, train_scenarios)),
                "n_fit_source_scenarios": len(train_scenarios),
                "training_split_manifest": training_split_manifest,
                "fit_seconds": fit_seconds[name],
                "scoring_seconds": None,
                "test_flows_per_second": None,
                "threshold": None,
                "passes_fpr_gate": False,
                "claim_status": "reproducible_local_evidence",
                **split,
            })
            continue

        cal_scores = model_scores(name, model, X_cal)
        threshold = threshold_at_target_fpr(y_cal, cal_scores)
        started = time.perf_counter()
        test_scores = model_scores(name, model, X_test)
        scoring_seconds = time.perf_counter() - started
        result = operating_metrics(y_test, test_scores, threshold)
        fpr = float(result["false_positive_rate"])
        rows.append({
            "protocol": protocol,
            "scenario": data.scenario,
            "held_scenario": data.scenario,
            "held_family": family,
            "seed": seed,
            "model": name,
            "status": "scored",
            "target_fpr": TARGET_FPR,
            "pass_fpr_limit": PASS_FPR,
            "n_fit_pool": n_fit_pool,
            "n_fit_model": fit_counts[name],
            "n_fit_model_normal": fit_class_counts[name]["normal"],
            "n_fit_model_botnet": fit_class_counts[name]["botnet"],
            "n_fit_pool_normal": n_fit_pool_normal,
            "n_fit_pool_botnet": n_fit_pool_botnet,
            "n_calibration": len(y_cal),
            "n_calibration_normal": n_cal_normals,
            "n_calibration_botnet": int(np.count_nonzero(y_cal == 1)),
            "n_test": len(y_test),
            "n_test_normal": normal_test,
            "n_test_botnet": botnet_test,
            "n_raw_scenario": data.raw_rows,
            "n_excluded": data.excluded_rows,
            "n_binary_labeled": data.n_rows,
            "n_normal": int(np.count_nonzero(data.labels == 0)),
            "n_botnet": int(np.count_nonzero(data.labels == 1)),
            "normal_prevalence": float(np.mean(data.labels == 0)),
            "botnet_prevalence": float(np.mean(data.labels)),
            "fit_scenarios": ",".join(map(str, train_scenarios)),
            "n_fit_source_scenarios": len(train_scenarios),
            "training_split_manifest": training_split_manifest,
            "fit_seconds": fit_seconds[name],
            "scoring_seconds": scoring_seconds,
            "test_flows_per_second": len(y_test) / scoring_seconds if scoring_seconds else None,
            "threshold": threshold,
            "passes_fpr_gate": fpr <= PASS_FPR,
            "claim_status": "reproducible_local_evidence",
            "label_provenance_caveat": "publisher-supplied Normal/Botnet annotations; not independently verified ground truth",
            "recall_status": (
                "unavailable_no_Botnet_test_flows" if botnet_test == 0 else "scored"
            ),
            "timestamp_timezone": "source timestamps are naive; no timezone conversion is inferred",
            "detection_delay_status": "not_reported_without_episode_identifiers",
            **split,
            **result,
        })
    return rows


def evaluate_holdout_protocol(protocol: str, seed: int = 42) -> pd.DataFrame:
    print("Verifying archive and all 13 input-file hashes.", flush=True)
    manifest, manifest_sha256 = verify_input_manifest()
    archive_sha256 = str(manifest["archive"]["sha256"])
    print("Loading compact arrays from the explicit 13-file archive extraction.", flush=True)
    data = {scenario: load_archive_scenario(scenario) for scenario in range(42, 55)}
    split = {scenario: fit_slices(capture) for scenario, capture in data.items()}
    rows: list[dict[str, object]] = []
    folds = holdout_folds(protocol)

    for fold_index, (family, held_scenarios, train_scenarios) in enumerate(folds, start=1):
        training_parts = [(data[scenario], split[scenario][0]) for scenario in train_scenarios]
        print(
            f"[{protocol}] fold {fold_index}/{len(folds)} family={family} "
            f"held={held_scenarios}; preparing fit rows",
            flush=True,
        )
        X_fit, y_fit, group_codes, scaler, vocabulary = _fit_matrix(training_parts)
        # One shared deterministic sample for all supervised controls.
        supervised_indices = stratified_sample_indices(group_codes, SUPERVISED_FIT_CAP, seed)
        models, fit_counts, fit_class_counts, fit_seconds = fit_models(
            X_fit, y_fit, group_codes, seed, supervised_indices
        )
        del X_fit, y_fit, group_codes
        print(
            f"[{protocol}] fold {fold_index}/{len(folds)} fitted "
            f"{', '.join(models)}; fit rows: {len(supervised_indices)} supervised",
            flush=True,
        )
        n_fit_pool = sum(data[scenario].labels[split[scenario][0]].size for scenario in train_scenarios)
        n_fit_pool_normal = sum(
            int(np.count_nonzero(data[scenario].labels[split[scenario][0]] == 0))
            for scenario in train_scenarios
        )
        n_fit_pool_botnet = n_fit_pool - n_fit_pool_normal
        training_split_manifest = json.dumps({
            str(scenario): {
                "n_fit": split[scenario][0].stop,
                "fit_start": _split_metadata(data[scenario], split[scenario])["fit_start"],
                "fit_end": _split_metadata(data[scenario], split[scenario])["fit_end"],
                "n_fit_normal": int(np.count_nonzero(data[scenario].labels[split[scenario][0]] == 0)),
                "n_fit_botnet": int(np.count_nonzero(data[scenario].labels[split[scenario][0]] == 1)),
            }
            for scenario in train_scenarios
        }, separators=(",", ":"))
        for held_scenario in held_scenarios:
            rows.extend(_evaluate_scenario(
                protocol=protocol,
                data=data[held_scenario],
                parts=split[held_scenario],
                models=models,
                fit_counts=fit_counts,
                fit_class_counts=fit_class_counts,
                fit_seconds=fit_seconds,
                scaler=scaler,
                vocabulary=vocabulary,
                train_scenarios=train_scenarios,
                training_split_manifest=training_split_manifest,
                family=family,
                seed=seed,
                n_fit_pool=n_fit_pool,
                n_fit_pool_normal=n_fit_pool_normal,
                n_fit_pool_botnet=n_fit_pool_botnet,
            ))
        del models, scaler
    results = pd.DataFrame(rows)
    results["source_archive_sha256"] = archive_sha256
    results["input_manifest_sha256"] = manifest_sha256
    expected = {(scenario, model) for scenario in range(42, 55) for model in expected_models()}
    actual = set(zip(results["scenario"], results["model"]))
    if actual != expected:
        raise RuntimeError(
            f"{protocol} did not score the complete scenario/model matrix; "
            f"missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}"
        )
    return results


def expected_models() -> list[str]:
    names = [
        "1-NN-Normal-Distance",
        "Logistic-Control",
        "RandomForest-Control",
        "RBF-OneClassSVM",
    ]
    if XGBClassifier is not None:
        names.append("XGBoost")
    return names


def _package_available(package: str) -> bool:
    try:
        version(package)
    except PackageNotFoundError:
        return False
    return True


def _finite_or_none(value: object) -> float | None:
    number = float(value)
    return number if np.isfinite(number) else None


def _json_safe_records(frame: pd.DataFrame) -> list[dict[str, object]]:
    records = frame.to_dict(orient="records")
    for record in records:
        for key, value in record.items():
            if isinstance(value, (float, np.floating)) and not np.isfinite(value):
                record[key] = None
    return records


def summarize_results(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    protocol = str(results["protocol"].iloc[0])
    expected_scenarios = set(range(42, 55))
    model_rows = []
    for model in expected_models():
        subset = results[results["model"] == model]
        scored = subset[subset["status"] == "scored"]
        passed = int((scored["false_positive_rate"] <= PASS_FPR).sum())
        model_rows.append({
            "protocol": protocol,
            "model": model,
            "scenarios_expected": len(expected_scenarios),
            "scenarios_scored": len(scored),
            "scenarios_passing_fpr_gate": passed,
            "gate_required_scenarios": PASS_SCENARIOS,
            "passes_11_of_13_gate": passed >= PASS_SCENARIOS,
            "macro_recall": _finite_or_none(scored["recall"].mean()) if len(scored) else None,
            "median_recall": _finite_or_none(scored["recall"].median()) if len(scored) else None,
            "macro_fpr": _finite_or_none(scored["false_positive_rate"].mean()) if len(scored) else None,
            "median_fpr": _finite_or_none(scored["false_positive_rate"].median()) if len(scored) else None,
            "median_false_alerts_per_million_normal": (
                _finite_or_none(scored["false_alerts_per_million_normal"].median()) if len(scored) else None
            ),
            "median_false_alerts_per_million_test_flows": (
                _finite_or_none(scored["false_alerts_per_million_test_flows"].median()) if len(scored) else None
            ),
            "seed": int(results["seed"].iloc[0]),
            "target_fpr": TARGET_FPR,
            "pass_fpr_limit": PASS_FPR,
        })
    summary = pd.DataFrame(model_rows)

    family_rows = []
    for (family, model), group in results.groupby(["held_family", "model"], sort=True):
        scored = group[group["status"] == "scored"]
        family_rows.append({
            "protocol": protocol,
            "held_family": family,
            "model": model,
            "scenarios_expected": len(group),
            "scenarios_scored": len(scored),
            "scenarios_passing_fpr_gate": int((scored["false_positive_rate"] <= PASS_FPR).sum()),
            "macro_recall": _finite_or_none(scored["recall"].mean()) if len(scored) else None,
            "macro_fpr": _finite_or_none(scored["false_positive_rate"].mean()) if len(scored) else None,
            "macro_false_alerts_per_million_normal": (
                _finite_or_none(scored["false_alerts_per_million_normal"].mean()) if len(scored) else None
            ),
        })
    family_summary = pd.DataFrame(family_rows)
    report = {
        "claim_status": "reproducible_local_evidence",
        "protocol": protocol,
        "seed": int(results["seed"].iloc[0]),
        "data_source": (
            "datasets/raw/ctu13/extracted from the user-staged CTU-13-Dataset.tar.bz2; "
            "official overview lists the associated Mega backup, but the archive transfer was not observed"
        ),
        "source_archive_sha256": str(results["source_archive_sha256"].iloc[0]),
        "input_manifest_sha256": str(results["input_manifest_sha256"].iloc[0]),
        "target_fpr": TARGET_FPR,
        "threshold_rule": "99.9th percentile of preceding Normal-only calibration scores, method=higher, frozen for test",
        "fpr_pass_gate": f"FPR <= {PASS_FPR} in at least {PASS_SCENARIOS} of 13 scenarios; unscorable scenarios fail",
        "supervised_fit_sampling": {
            "maximum_rows": SUPERVISED_FIT_CAP,
            "strata": "source scenario and Normal/Botnet label, proportional largest-remainder quotas",
            "same_rows_for_all_supervised_models": True,
        },
        "ocsvm_fit_sampling": {
            "maximum_normal_rows": OCSVM_NORMAL_CAP,
            "strata": "source scenario, proportional largest-remainder quotas",
        },
        "nearest_neighbor_fit_sampling": {
            "maximum_normal_rows": OCSVM_NORMAL_CAP,
            "strata": "source scenario, proportional largest-remainder quotas",
            "distance": "Euclidean distance to nearest sampled Normal fit flow",
        },
        "random_forest_per_tree_sample_cap": RF_TREE_SAMPLE_CAP,
        "model_configuration": {
            "logistic_regression": "max_iter=1000, class_weight=balanced",
            "random_forest": "100 trees, class_weight=balanced, bootstrap sample cap=100000 rows/tree",
            "rbf_one_class_svm": "kernel=rbf, nu=0.01, gamma=scale",
            "nearest_neighbor": "Euclidean, 1 nearest sampled Normal fit flow",
            "xgboost": "100 trees, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, hist, max_bin=64",
        },
        "runtime_environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "logical_cpus": os.cpu_count(),
            "packages": {
                package: version(package)
                for package in ("numpy", "pandas", "scikit-learn", "scipy", "xgboost")
                if _package_available(package)
            },
        },
        "intervals": "exact two-sided 95% Clopper-Pearson binomial intervals per scenario",
        "models": _json_safe_records(summary),
        "family_summary": _json_safe_records(family_summary),
        "unscorable_rows": results.loc[results["status"] != "scored", ["scenario", "model"]].to_dict(orient="records"),
        "claim_limit": (
            "These same-network CTU-13 evaluations do not establish cross-network generalization. "
            "Leave-one-family-out and leave-one-scenario-out are distinct estimands."
        ),
    }
    return summary, family_summary, report


def write_results(results: pd.DataFrame, output_dir: Path = OUTPUT_DIR) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    protocol = str(results["protocol"].iloc[0])
    summary, family_summary, report = summarize_results(results)
    stem = f"ctu13_13_scenarios_{protocol}"
    paths = [
        output_dir / f"{stem}_detailed.csv",
        output_dir / f"{stem}_summary.csv",
        output_dir / f"{stem}_family_summary.csv",
        output_dir / f"{stem}_summary.json",
    ]
    results.to_csv(paths[0], index=False)
    summary.to_csv(paths[1], index=False)
    family_summary.to_csv(paths[2], index=False)
    paths[3].write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        choices=["leave_family", "leave_scenario", "all"],
        default="all",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    protocols = ["leave_family", "leave_scenario"] if args.protocol == "all" else [args.protocol]
    for protocol in protocols:
        results = evaluate_holdout_protocol(protocol, seed=args.seed)
        for path in write_results(results, args.output_dir):
            print(path)
        _, _, report = summarize_results(results)
        for model in report["models"]:
            print(
                f"{protocol} {model['model']}: "
                f"FPR gate {model['scenarios_passing_fpr_gate']}/13 "
                f"({'PASS' if model['passes_11_of_13_gate'] else 'FAIL'}); "
                f"macro recall={model['macro_recall']:.4f}, macro FPR={model['macro_fpr']:.6f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
