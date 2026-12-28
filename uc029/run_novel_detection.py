"""Run chronological CTU-13 novelty baselines without touching earlier results."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from benchmark.ctu13_multi_scenario_benchmark import (
    FAMILY_SCENARIOS,
    SCENARIOS,
    load_binary_flows,
    scenario_path,
)
from uc029.novel_detection import (
    TARGET_FPRS,
    aggregate_group_windows,
    bootstrap_operating_intervals,
    chronological_split,
    conformal_threshold,
    episode_delay_status,
    fixed_fpr_threshold,
    group_edge_scores,
    nearest_benign_distance,
    operating_metrics,
    residualize_features,
    transition_features,
)

RESULTS_DIR = Path(__file__).resolve().parent / "novel_detection" / "results"
RESULT_KEY = [
    "protocol", "scenario", "seed", "detector", "threshold_method", "target_fpr"
]
PLACEHOLDER_STATUSES = {"not_run_bounded_resume", "unscorable_missing_local_capture"}
FAMILY_FOR_SCENARIO = {
    scenario: family
    for family, scenarios in FAMILY_SCENARIOS.items()
    for scenario in scenarios
}


def _time_blocks(timestamps: pd.Series, width: str = "10min") -> np.ndarray:
    return pd.to_datetime(timestamps).dt.floor(width).to_numpy()


def _write_csv_atomically(frame: pd.DataFrame, output: Path, *, replace: bool) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            frame.to_csv(stream, index=False)
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(temporary, output)
        else:
            os.link(temporary, output)
            temporary.unlink()
        directory_fd = os.open(output.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


def merge_chunk_atomically(output: Path, chunk: pd.DataFrame) -> pd.DataFrame:
    """Replace only not-run placeholders for the same protocol/scenario chunk."""
    missing_columns = set(RESULT_KEY + ["status"]).difference(chunk.columns)
    if missing_columns:
        raise ValueError(f"chunk is missing result columns: {sorted(missing_columns)}")
    if chunk.empty:
        raise ValueError("refusing to merge an empty result chunk")
    if chunk.duplicated(RESULT_KEY).any():
        raise ValueError("result chunk contains duplicate protocol/model/threshold keys")

    if output.exists():
        existing = pd.read_csv(output)
        if "seed" not in existing:
            existing["seed"] = 42
        if not set(RESULT_KEY + ["status"]).issubset(existing.columns):
            raise ValueError(f"existing results have an incompatible schema: {output}")
    else:
        existing = pd.DataFrame(columns=chunk.columns)

    chunk_scenarios = chunk[["protocol", "scenario", "seed"]].drop_duplicates()
    remove_placeholder = pd.Series(False, index=existing.index)
    for row in chunk_scenarios.itertuples(index=False):
        matching = (
            existing["protocol"].eq(row.protocol)
            & existing["scenario"].eq(row.scenario)
            & existing["seed"].eq(row.seed)
            & existing["status"].astype(str).isin(PLACEHOLDER_STATUSES)
        )
        remove_placeholder |= matching

    retained = existing.loc[~remove_placeholder].copy()
    scored_keys = retained.loc[retained["status"].eq("scored"), RESULT_KEY]
    key_overlap = chunk.merge(scored_keys.drop_duplicates(), on=RESULT_KEY, how="inner")
    if not key_overlap.empty:
        raise ValueError("refusing to replace previously scored result rows")

    all_columns = list(dict.fromkeys([*retained.columns, *chunk.columns]))
    retained_columns = [
        column for column in retained.columns if not retained[column].isna().all()
    ]
    chunk_columns = [
        column for column in chunk.columns if not chunk[column].isna().all()
    ]
    merged = pd.concat(
        [retained[retained_columns], chunk[chunk_columns]],
        ignore_index=True,
        sort=False,
    )
    merged = merged.reindex(columns=all_columns)
    merged = merged.sort_values(
        ["protocol", "scenario", "seed", "detector", "target_fpr", "threshold_method"],
        kind="stable",
        na_position="last",
    ).reset_index(drop=True)
    _write_csv_atomically(merged, output, replace=output.exists())
    return merged


def _capture_provenance(scenario: int) -> dict[str, object]:
    path = scenario_path(scenario)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return {
        "source_capture": path.name,
        "source_capture_bytes": path.stat().st_size,
        "source_capture_sha256": digest.hexdigest(),
    }


def _unscorable_rows(
    scenario: int, detector: str, protocol: str, reason: str, seed: int = 42
) -> list[dict[str, object]]:
    protocol_name = {
        "future_time": "future_time_within_capture",
        "leave_capture": "leave_capture_then_future_time",
        "leave_family": "leave_family_then_future_time",
        "future_time_within_capture": "future_time_within_capture",
        "leave_capture_then_future_time": "leave_capture_then_future_time",
        "leave_family_then_future_time": "leave_family_then_future_time",
    }[protocol]
    return [{
        "protocol": protocol_name,
        "scenario": scenario,
        "seed": seed,
        "family": FAMILY_FOR_SCENARIO.get(scenario),
        "detector": detector,
        "threshold_method": method,
        "target_fpr": target_fpr,
        "status": reason,
        "failure_reason": reason,
        "fpr_status": reason,
        "recall_status": reason,
        "recall": None,
        "false_positive_rate": None,
        "fpr_ci95_low": None,
        "fpr_ci95_high": None,
        "bootstrap_fpr_low": None,
        "bootstrap_fpr_high": None,
        "episode_delay_status": "unavailable_episode_identifiers",
        "episode_count": None,
        "median_detection_delay_seconds": None,
    } for target_fpr in TARGET_FPRS for method in (
        "fixed_fpr_order_statistic", "split_conformal"
    )]


def _score_rows(
    *,
    scenario: int,
    detector: str,
    labels: tuple[np.ndarray, np.ndarray],
    calibration_scores: np.ndarray,
    test_scores: np.ndarray,
    calibration_timestamps: pd.Series,
    test_timestamps: pd.Series,
    seed: int,
    delay_status: dict[str, object],
    protocol: str = "future_time_within_capture",
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    y_cal = np.asarray(labels[0], dtype=np.uint8)
    y_test = np.asarray(labels[1], dtype=np.uint8)
    if not np.any(y_cal == 0):
        return _unscorable_rows(
            scenario, detector, protocol, "unscorable_no_normal_calibration_rows",
            seed=seed,
        )
    for target_fpr in TARGET_FPRS:
        thresholds = {
            "fixed_fpr_order_statistic": fixed_fpr_threshold(
                y_cal, calibration_scores, target_fpr
            ),
            "split_conformal": conformal_threshold(y_cal, calibration_scores, target_fpr),
        }
        for method, threshold in thresholds.items():
            metrics = operating_metrics(y_test, test_scores, threshold)
            intervals = bootstrap_operating_intervals(
                y_test,
                test_scores,
                threshold,
                _time_blocks(test_timestamps),
                seed=seed + scenario,
            )
            rows.append({
                "protocol": protocol,
                "scenario": scenario,
                "family": FAMILY_FOR_SCENARIO.get(scenario),
                "detector": detector,
                "threshold_method": method,
                "target_fpr": target_fpr,
                "threshold": threshold,
                "n_calibration_normal": int(np.count_nonzero(y_cal == 0)),
                "n_test_normal": metrics["n_normal"],
                "n_test_attack": metrics["n_attack"],
                "status": "scored" if metrics["n_normal"] else "unscorable_no_normal_test_rows",
                "fpr_status": "scored" if metrics["n_normal"] else "unscorable_no_normal_test_rows",
                "recall_status": (
                    "scored" if metrics["n_attack"] else "unscorable_no_attack_test_rows"
                ),
                **metrics,
                **intervals,
                **delay_status,
                "calibration_start": calibration_timestamps.min().isoformat(),
                "test_start": test_timestamps.min().isoformat(),
                "test_end": test_timestamps.max().isoformat(),
                "seed": seed,
                "exchangeability_note": (
                    "Split-conformal finite-sample coverage requires exchangeability; "
                    "calibration/test time and capture shift is not covered."
                ),
            })
    return rows


def evaluate_scenario(scenario: int, seed: int = 42) -> list[dict[str, object]]:
    frame = load_binary_flows(scenario)
    frame["family"] = FAMILY_FOR_SCENARIO[scenario]
    delay_status = episode_delay_status(frame)
    rows: list[dict[str, object]] = []

    transitions = transition_features(frame)
    fit, calibration, test = chronological_split(transitions)
    benign_fit = fit.loc[fit["label"] == 0]
    fit_columns = [column for column in transitions.columns if column.startswith(("log1p_", "delta_"))]
    if benign_fit.empty:
        for detector in (
            "benign_transition_1nn",
            "source_residual_transition_1nn",
            "family_residual_transition_1nn",
        ):
            rows.extend(_unscorable_rows(
                scenario, detector, "future_time", "unscorable_no_benign_training_support",
                seed=seed,
            ))
    else:
        cal_scores, test_scores = nearest_benign_distance(
            benign_fit[fit_columns].to_numpy(),
            calibration[fit_columns].to_numpy(),
            test[fit_columns].to_numpy(),
            seed=seed,
        )
        rows.extend(_score_rows(
            scenario=scenario,
            detector="benign_transition_1nn",
            labels=(calibration["label"].to_numpy(), test["label"].to_numpy()),
            calibration_scores=cal_scores,
            test_scores=test_scores,
            calibration_timestamps=calibration["completion_timestamp"],
            test_timestamps=test["completion_timestamp"],
            seed=seed,
            delay_status=delay_status,
        ))
        for nuisance_column, detector in (
            ("SrcAddr", "source_residual_transition_1nn"),
            ("family", "family_residual_transition_1nn"),
        ):
            residual_fit, residual_cal = residualize_features(
                benign_fit[fit_columns].to_numpy(),
                calibration[fit_columns].to_numpy(),
                benign_fit[nuisance_column].fillna("").astype(str).to_numpy(),
                calibration[nuisance_column].fillna("").astype(str).to_numpy(),
            )
            _, residual_test = residualize_features(
                benign_fit[fit_columns].to_numpy(),
                test[fit_columns].to_numpy(),
                benign_fit[nuisance_column].fillna("").astype(str).to_numpy(),
                test[nuisance_column].fillna("").astype(str).to_numpy(),
            )
            cal_scores, test_scores = nearest_benign_distance(
                residual_fit, residual_cal, residual_test, seed=seed
            )
            rows.extend(_score_rows(
                scenario=scenario,
                detector=detector,
                labels=(calibration["label"].to_numpy(), test["label"].to_numpy()),
                calibration_scores=cal_scores,
                test_scores=test_scores,
                calibration_timestamps=calibration["completion_timestamp"],
                test_timestamps=test["completion_timestamp"],
                seed=seed,
                delay_status=delay_status,
            ))

    grouped = aggregate_group_windows(frame)
    fit_groups, calibration_groups, test_groups = chronological_split(
        grouped, timestamp_column="window_start"
    )
    benign_group_fit = fit_groups.loc[fit_groups["label"] == 0]
    if benign_group_fit.empty:
        rows.extend(_unscorable_rows(
            scenario, "benign_group_edge", "future_time",
            "unscorable_no_benign_group_training_support",
            seed=seed,
        ))
    else:
        cal_scores = group_edge_scores(benign_group_fit, calibration_groups)
        test_scores = group_edge_scores(benign_group_fit, test_groups)
        rows.extend(_score_rows(
            scenario=scenario,
            detector="benign_group_edge",
            labels=(calibration_groups["label"].to_numpy(), test_groups["label"].to_numpy()),
            calibration_scores=cal_scores,
            test_scores=test_scores,
            calibration_timestamps=calibration_groups["window_start"],
            test_timestamps=test_groups["window_start"],
            seed=seed,
            delay_status=delay_status,
        ))
    provenance = _capture_provenance(scenario)
    for row in rows:
        row.update(provenance)
    return rows


def _sample_rows(frame: pd.DataFrame, limit: int, seed: int) -> pd.DataFrame:
    if len(frame) <= limit:
        return frame
    return frame.iloc[np.sort(np.random.default_rng(seed).choice(len(frame), limit, replace=False))]


def holdout_training_scenarios(scenario: int, protocol: str) -> list[int]:
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown CTU-13 scenario: {scenario}")
    if protocol == "leave_capture":
        return [candidate for candidate in SCENARIOS if candidate != scenario]
    if protocol == "leave_family":
        excluded = FAMILY_SCENARIOS[FAMILY_FOR_SCENARIO[scenario]]
        return [candidate for candidate in SCENARIOS if candidate not in excluded]
    raise ValueError(f"unsupported group holdout protocol: {protocol}")


def evaluate_group_holdout(
    scenario: int, *, protocol: str, seed: int = 42
) -> list[dict[str, object]]:
    """Train on other captures/families and calibrate/test later in the held-out capture."""
    held_family = FAMILY_FOR_SCENARIO[scenario]
    if protocol == "leave_capture":
        training_scenarios = holdout_training_scenarios(scenario, protocol)
        protocol_name = "leave_capture_then_future_time"
    elif protocol == "leave_family":
        training_scenarios = holdout_training_scenarios(scenario, protocol)
        protocol_name = "leave_family_then_future_time"
    else:
        raise ValueError(f"unsupported group holdout protocol: {protocol}")

    train_transition_features: list[np.ndarray] = []
    train_sources: list[np.ndarray] = []
    train_families: list[np.ndarray] = []
    train_groups: list[pd.DataFrame] = []
    for training_scenario in training_scenarios:
        source_frame = load_binary_flows(training_scenario)
        source_frame["family"] = FAMILY_FOR_SCENARIO[training_scenario]
        source_transitions = transition_features(source_frame)
        source_benign = source_transitions.loc[source_transitions["label"] == 0]
        source_benign = _sample_rows(source_benign, 2_000, seed + training_scenario)
        columns = [
            column for column in source_transitions.columns
            if column.startswith(("log1p_", "delta_"))
        ]
        train_transition_features.append(source_benign[columns].to_numpy())
        train_sources.append(source_benign["SrcAddr"].fillna("").astype(str).to_numpy())
        train_families.append(source_benign["family"].astype(str).to_numpy())
        grouped = aggregate_group_windows(source_frame)
        grouped = grouped.loc[grouped["label"] == 0]
        train_groups.append(_sample_rows(grouped, 2_000, seed + training_scenario))
        del source_frame, source_transitions, source_benign, grouped

    target_frame = load_binary_flows(scenario)
    target_frame["family"] = held_family
    delay_status = episode_delay_status(target_frame)
    target_transitions = transition_features(target_frame)
    _, calibration, test = chronological_split(target_transitions)
    feature_columns = [
        column for column in target_transitions.columns
        if column.startswith(("log1p_", "delta_"))
    ]
    train_features = np.concatenate(train_transition_features)
    train_source = np.concatenate(train_sources)
    train_family = np.concatenate(train_families)
    rows: list[dict[str, object]] = []
    cal_scores, test_scores = nearest_benign_distance(
        train_features,
        calibration[feature_columns].to_numpy(),
        test[feature_columns].to_numpy(),
        seed=seed,
    )
    rows.extend(_score_rows(
        scenario=scenario,
        detector="benign_transition_1nn",
        labels=(calibration["label"].to_numpy(), test["label"].to_numpy()),
        calibration_scores=cal_scores,
        test_scores=test_scores,
        calibration_timestamps=calibration["completion_timestamp"],
        test_timestamps=test["completion_timestamp"],
        seed=seed,
        delay_status=delay_status,
        protocol=protocol_name,
    ))
    for nuisance, train_group, detector in (
        ("SrcAddr", train_source, "source_residual_transition_1nn"),
        ("family", train_family, "family_residual_transition_1nn"),
    ):
        residual_fit, residual_cal = residualize_features(
            train_features, calibration[feature_columns].to_numpy(), train_group,
            calibration[nuisance].fillna("").astype(str).to_numpy(),
        )
        _, residual_test = residualize_features(
            train_features, test[feature_columns].to_numpy(), train_group,
            test[nuisance].fillna("").astype(str).to_numpy(),
        )
        cal_scores, test_scores = nearest_benign_distance(
            residual_fit, residual_cal, residual_test, seed=seed
        )
        rows.extend(_score_rows(
            scenario=scenario,
            detector=detector,
            labels=(calibration["label"].to_numpy(), test["label"].to_numpy()),
            calibration_scores=cal_scores,
            test_scores=test_scores,
            calibration_timestamps=calibration["completion_timestamp"],
            test_timestamps=test["completion_timestamp"],
            seed=seed,
            delay_status=delay_status,
            protocol=protocol_name,
        ))

    grouped_target = aggregate_group_windows(target_frame)
    _, calibration_groups, test_groups = chronological_split(
        grouped_target, timestamp_column="window_start"
    )
    benign_group_fit = pd.concat(train_groups, ignore_index=True)
    cal_scores = group_edge_scores(benign_group_fit, calibration_groups)
    test_scores = group_edge_scores(benign_group_fit, test_groups)
    rows.extend(_score_rows(
        scenario=scenario,
        detector="benign_group_edge",
        labels=(calibration_groups["label"].to_numpy(), test_groups["label"].to_numpy()),
        calibration_scores=cal_scores,
        test_scores=test_scores,
        calibration_timestamps=calibration_groups["window_start"],
        test_timestamps=test_groups["window_start"],
        seed=seed,
        delay_status=delay_status,
        protocol=protocol_name,
    ))
    return rows


def run(
    scenarios: list[int],
    seed: int = 42,
    protocols: tuple[str, ...] = ("future_time",),
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for scenario in scenarios:
        for protocol in protocols:
            try:
                if protocol == "future_time":
                    scenario_path(scenario)
                    rows.extend(evaluate_scenario(scenario, seed=seed))
                elif protocol in ("leave_capture", "leave_family"):
                    rows.extend(evaluate_group_holdout(
                        scenario, protocol=protocol, seed=seed
                    ))
                else:
                    raise ValueError(f"unsupported protocol: {protocol}")
            except FileNotFoundError:
                protocol_name = {
                    "future_time": "future_time_within_capture",
                    "leave_capture": "leave_capture_then_future_time",
                    "leave_family": "leave_family_then_future_time",
                }[protocol]
                for detector in (
                    "benign_transition_1nn",
                    "source_residual_transition_1nn",
                    "family_residual_transition_1nn",
                    "benign_group_edge",
                ):
                    for target_fpr in TARGET_FPRS:
                        rows.append({
                            "protocol": protocol_name,
                            "scenario": scenario,
                            "seed": seed,
                            "family": FAMILY_FOR_SCENARIO.get(scenario),
                            "detector": detector,
                            "threshold_method": None,
                            "target_fpr": target_fpr,
                            "status": "unscorable_missing_local_capture",
                            "failure_reason": (
                                "one or more required authorized local CTU-13 captures are missing"
                            ),
                            "fpr_status": "unscorable_missing_local_capture",
                            "recall_status": "unscorable_missing_local_capture",
                            "recall": None,
                            "false_positive_rate": None,
                            "fpr_ci95_low": None,
                            "fpr_ci95_high": None,
                            "bootstrap_fpr_low": None,
                            "bootstrap_fpr_high": None,
                            "episode_delay_status": "unavailable_episode_identifiers",
                            "episode_count": None,
                            "median_detection_delay_seconds": None,
                        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", nargs="+", type=int, default=list(SCENARIOS))
    parser.add_argument(
        "--protocols",
        nargs="+",
        choices=("future_time", "leave_capture", "leave_family"),
        default=("future_time",),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--force", action="store_true", help="replace this run's output CSV")
    parser.add_argument(
        "--merge",
        action="store_true",
        help="atomically merge this chunk into existing results, replacing only not-run placeholders",
    )
    args = parser.parse_args()
    if any(scenario not in SCENARIOS for scenario in args.scenarios):
        parser.error("scenarios must be CTU-13 scenarios 42 through 54")
    output = args.output_dir / "per_scenario.csv"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if output.exists() and not args.force and not args.merge:
        raise FileExistsError(f"refusing to overwrite existing results: {output}; use --force")
    results = run(args.scenarios, seed=args.seed, protocols=tuple(args.protocols))
    if args.merge:
        merge_chunk_atomically(output, results)
    else:
        _write_csv_atomically(results, output, replace=args.force)
    print(f"Wrote {len(results)} per-scenario records to {output}")


if __name__ == "__main__":
    main()
