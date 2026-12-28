import hashlib
import warnings

import numpy as np
import pandas as pd
import pytest

from uc029.novel_detection import (
    aggregate_group_windows,
    bootstrap_operating_intervals,
    chronological_split,
    conformal_threshold,
    episode_delay_status,
    fixed_fpr_threshold,
    group_edge_scores,
    operating_metrics,
    residualize_features,
    split_by_group,
    transition_features,
)
from uc029.run_novel_detection import (
    FAMILY_FOR_SCENARIO,
    evaluate_scenario,
    evaluate_group_holdout,
    holdout_training_scenarios,
    merge_chunk_atomically,
)
from uc029.run_novel_detection_batch import chunk_state, expected_chunk_keys
from uc029.summarize_novel_detection import summarize_results


def test_novel_detection_split_is_chronological_and_keeps_timestamp_groups():
    times = pd.to_datetime([
        "2026-01-01 00:00:00",
        "2026-01-01 00:00:01",
        "2026-01-01 00:00:02",
        "2026-01-01 00:00:02",
        "2026-01-01 00:00:03",
        "2026-01-01 00:00:04",
        "2026-01-01 00:00:05",
        "2026-01-01 00:00:06",
        "2026-01-01 00:00:07",
        "2026-01-01 00:00:08",
    ])
    fit, calibration, test = chronological_split(
        pd.DataFrame({"completion_timestamp": times, "x": np.arange(len(times))})
    )
    assert fit["completion_timestamp"].max() < calibration["completion_timestamp"].min()
    assert calibration["completion_timestamp"].max() < test["completion_timestamp"].min()
    assert not ((fit["completion_timestamp"] == times[2]).any()
                and (calibration["completion_timestamp"] == times[2]).any())


def test_capture_group_split_never_shares_held_out_capture():
    frame = pd.DataFrame({"capture": ["a", "a", "b", "b", "c"], "x": range(5)})
    fit, held_out = split_by_group(frame, "capture", ["b"])
    assert set(fit["capture"]).isdisjoint(held_out["capture"])
    assert set(held_out["capture"]) == {"b"}


@pytest.mark.parametrize("scenario", range(42, 55))
def test_capture_and_family_training_folds_exclude_the_held_out_group(scenario):
    capture_train = holdout_training_scenarios(scenario, "leave_capture")
    family_train = holdout_training_scenarios(scenario, "leave_family")
    assert scenario not in capture_train
    assert all(FAMILY_FOR_SCENARIO[value] != FAMILY_FOR_SCENARIO[scenario]
               for value in family_train)


def test_fixed_fpr_threshold_respects_target_and_ties_conservatively():
    labels = np.zeros(100, dtype=np.uint8)
    scores = np.r_[np.arange(98, dtype=float), [100.0, 100.0]]
    threshold = fixed_fpr_threshold(labels, scores, 0.01)
    assert np.count_nonzero(scores >= threshold) <= 1
    assert fixed_fpr_threshold(labels, scores, 0.001) > scores.max()
    with pytest.raises(ValueError, match="normal-only"):
        fixed_fpr_threshold(np.ones(4), np.arange(4), 0.01)


def test_split_conformal_threshold_is_strict_at_ties_and_respects_finite_sample_rank():
    scores = np.r_[np.arange(99, dtype=float), 100.0]
    labels = np.zeros(100, dtype=np.uint8)
    threshold = conformal_threshold(labels, scores, alpha=0.01)
    assert threshold > scores.max()
    assert conformal_threshold(labels[:4], scores[:4], alpha=0.1) > scores[3]


def test_operating_metrics_mark_absent_attack_class_unscorable():
    metrics = operating_metrics(np.zeros(12), np.arange(12), threshold=11)
    assert metrics["false_positive_rate"] == pytest.approx(1 / 12)
    assert metrics["recall"] is None
    assert metrics["recall_ci95_low"] is None


def test_source_residual_removes_signal_but_shuffled_placebo_does_not():
    rng = np.random.default_rng(7)
    source = np.repeat(np.arange(4), 40)
    source_signal = np.repeat(np.array([-5.0, -1.0, 2.0, 7.0]), 40)
    features = np.column_stack([source_signal, rng.normal(size=len(source))])
    residual, _ = residualize_features(features, features, source, source)
    placebo = rng.permutation(source)
    placebo_residual, _ = residualize_features(features, features, placebo, placebo)
    actual_residual_ratio = np.var(residual[:, 0]) / np.var(features[:, 0])
    placebo_residual_ratio = np.var(placebo_residual[:, 0]) / np.var(features[:, 0])
    assert actual_residual_ratio < 0.02
    assert placebo_residual_ratio > 0.8


def test_episode_delay_is_explicitly_unavailable_without_episode_ids():
    status = episode_delay_status(pd.DataFrame({
        "label": [0, 1],
        "completion_timestamp": pd.to_datetime(["2026-01-01", "2026-01-02"]),
    }))
    assert status == {
        "episode_delay_status": "unavailable_episode_identifiers",
        "episode_count": None,
        "median_detection_delay_seconds": None,
    }


def test_synthetic_scenario_runs_all_detector_thresholds_with_intervals(monkeypatch, tmp_path):
    frame = synthetic_capture()
    monkeypatch.setattr("uc029.run_novel_detection.load_binary_flows", lambda _: frame)
    capture = tmp_path / "capture20110810.binetflow"
    capture.write_bytes(b"fixture capture fingerprint")
    monkeypatch.setattr("uc029.run_novel_detection.scenario_path", lambda _: capture)
    rows = evaluate_scenario(42, seed=9)
    assert len(rows) == 24
    assert {row["detector"] for row in rows} == {
        "benign_transition_1nn",
        "source_residual_transition_1nn",
        "family_residual_transition_1nn",
        "benign_group_edge",
    }
    assert {row["target_fpr"] for row in rows} == {0.0001, 0.001, 0.01}
    assert all(row["status"] == "scored" for row in rows)
    assert all(row["bootstrap_blocks"] > 1 for row in rows)
    assert all(row["median_detection_delay_seconds"] is None for row in rows)
    assert all(row["source_capture"] == capture.name for row in rows)
    assert all(row["source_capture_bytes"] == capture.stat().st_size for row in rows)
    expected_hash = hashlib.sha256(b"fixture capture fingerprint").hexdigest()
    assert all(row["source_capture_sha256"] == expected_hash for row in rows)


def synthetic_capture():
    count = 600
    index = np.arange(count)
    labels = (index % 4 == 0).astype(np.uint8)
    return pd.DataFrame({
        "completion_timestamp": pd.date_range("2026-01-01", periods=count, freq="min"),
        "label": labels,
        "SrcAddr": [f"src-{value % 5}" for value in index],
        "DstAddr": [f"dst-{value % 4}" for value in index],
        "Proto": ["tcp" if value % 2 else "udp" for value in index],
        "Dur": 1.0 + labels,
        "TotPkts": 2.0 + labels,
        "TotBytes": 10.0 + 100 * labels,
        "SrcBytes": 5.0 + 50 * labels,
        "sTos": 0.0,
        "dTos": 0.0,
    })


def test_leave_family_evaluator_scores_only_supported_tracks(monkeypatch):
    frame = synthetic_capture()
    monkeypatch.setattr("uc029.run_novel_detection.load_binary_flows", lambda _: frame)
    rows = evaluate_group_holdout(42, protocol="leave_family", seed=12)
    assert len(rows) == 24
    assert {row["protocol"] for row in rows} == {"leave_family_then_future_time"}
    assert {row["detector"] for row in rows} == {
        "benign_transition_1nn",
        "source_residual_transition_1nn",
        "family_residual_transition_1nn",
        "benign_group_edge",
    }
    assert all(row["status"] == "scored" for row in rows)


def test_atomic_chunk_merge_replaces_only_matching_placeholders_and_preserves_scores(tmp_path):
    output = tmp_path / "per_scenario.csv"
    existing = pd.DataFrame([
        {
            "protocol": "future_time_within_capture",
            "scenario": 42,
            "seed": 42,
            "detector": "detector-a",
            "threshold_method": None,
            "target_fpr": 0.01,
            "status": "not_run_bounded_resume",
            "false_positive_rate": None,
            "episode_count": None,
        },
        {
            "protocol": "leave_capture_then_future_time",
            "scenario": 42,
            "seed": 42,
            "detector": "detector-a",
            "threshold_method": None,
            "target_fpr": 0.01,
            "status": "not_run_bounded_resume",
            "false_positive_rate": None,
            "episode_count": None,
        },
        {
            "protocol": "future_time_within_capture",
            "scenario": 43,
            "seed": 42,
            "detector": "detector-b",
            "threshold_method": "fixed_fpr_order_statistic",
            "target_fpr": 0.01,
            "status": "scored",
            "false_positive_rate": 0.02,
            "episode_count": None,
        },
    ])
    existing.to_csv(output, index=False)
    chunk = pd.DataFrame([
        {
            "protocol": "future_time_within_capture",
            "scenario": 42,
            "seed": 42,
            "detector": "detector-a",
            "threshold_method": method,
            "target_fpr": 0.01,
            "status": "scored",
            "false_positive_rate": value,
            "episode_count": None,
        }
        for method, value in (
            ("fixed_fpr_order_statistic", 0.03),
            ("split_conformal", 0.02),
        )
    ])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)
        merged = merge_chunk_atomically(output, chunk)

    assert len(merged) == 4
    assert not (
        merged.protocol.eq("future_time_within_capture")
        & merged.scenario.eq(42)
        & merged.status.eq("not_run_bounded_resume")
    ).any()
    assert (
        merged.protocol.eq("leave_capture_then_future_time")
        & merged.scenario.eq(42)
        & merged.status.eq("not_run_bounded_resume")
    ).sum() == 1
    retained = merged.loc[merged.scenario.eq(43)].iloc[0]
    assert retained["status"] == "scored"
    assert retained["false_positive_rate"] == pytest.approx(0.02)
    assert not caught
    assert not list(tmp_path.glob("*.tmp"))
    assert not list(tmp_path.glob(".*.tmp"))


def test_atomic_chunk_merge_refuses_to_replace_a_completed_score(tmp_path):
    output = tmp_path / "per_scenario.csv"
    completed = pd.DataFrame([{
        "protocol": "future_time_within_capture",
        "scenario": 42,
        "seed": 42,
        "detector": "detector-a",
        "threshold_method": "fixed_fpr_order_statistic",
        "target_fpr": 0.01,
        "status": "scored",
        "false_positive_rate": 0.02,
    }])
    completed.to_csv(output, index=False)
    before = output.read_bytes()
    with pytest.raises(ValueError, match="previously scored"):
        merge_chunk_atomically(output, completed.copy())
    assert output.read_bytes() == before


def test_atomic_merge_preserves_same_scenario_rows_from_other_seeds(tmp_path):
    output = tmp_path / "per_scenario.csv"
    completed = pd.DataFrame([{
        "protocol": "future_time_within_capture",
        "scenario": 42,
        "seed": 42,
        "detector": "detector-a",
        "threshold_method": "fixed_fpr_order_statistic",
        "target_fpr": 0.01,
        "status": "scored",
        "false_positive_rate": 0.02,
    }])
    completed.to_csv(output, index=False)
    second_seed = completed.assign(seed=43, false_positive_rate=0.03)

    merged = merge_chunk_atomically(output, second_seed)

    assert set(merged["seed"]) == {42, 43}
    assert merged.set_index("seed")["false_positive_rate"].to_dict() == {
        42: pytest.approx(0.02),
        43: pytest.approx(0.03),
    }


def test_multiseed_resume_recognizes_complete_and_partial_chunks(tmp_path):
    output = tmp_path / "per_scenario.csv"
    keys = expected_chunk_keys("future_time", 42, 42)
    complete = pd.DataFrame([
        {
            "protocol": protocol,
            "scenario": scenario,
            "seed": seed,
            "detector": detector,
            "threshold_method": method,
            "target_fpr": target_fpr,
            "status": "scored",
        }
        for protocol, scenario, seed, detector, method, target_fpr in keys
    ])
    complete.to_csv(output, index=False)
    assert chunk_state(output, "future_time", 42, 42) == "complete"
    assert chunk_state(output, "future_time", 42, 43) == "pending"

    complete.iloc[:1].to_csv(output, index=False)
    assert chunk_state(output, "future_time", 42, 42) == "partial"

    pd.DataFrame([{
        "protocol": "future_time_within_capture",
        "scenario": 42,
        "seed": 43,
        "detector": "benign_transition_1nn",
        "threshold_method": None,
        "target_fpr": 0.0001,
        "status": "not_run_bounded_resume",
    }]).to_csv(output, index=False)
    assert chunk_state(output, "future_time", 42, 43) == "pending"


def test_strict_fpr_summary_separates_flow_and_edge_units_and_unscorable_recall():
    base = {
        "protocol": "future_time_within_capture",
        "seed": 42,
        "threshold_method": "fixed_fpr_order_statistic",
        "target_fpr": 0.0001,
        "status": "scored",
        "fpr_status": "scored",
    }
    results = pd.DataFrame([
        {
            **base, "scenario": 42, "detector": "benign_transition_1nn",
            "false_positive_rate": 0.001, "recall": 0.2,
            "recall_status": "scored",
        },
        {
            **base, "scenario": 43, "detector": "benign_transition_1nn",
            "false_positive_rate": 0.003, "recall": None,
            "recall_status": "unscorable_no_attack_test_rows",
        },
        {
            **base, "scenario": 42, "detector": "benign_group_edge",
            "false_positive_rate": 0.004, "recall": 0.1,
            "recall_status": "scored",
        },
    ])

    summary = summarize_results(results).set_index("detector")

    flow = summary.loc["benign_transition_1nn"]
    assert flow["fpr_unit"] == "flows"
    assert flow["median_realized_fpr_pct"] == pytest.approx(0.2)
    assert flow["n_recall_scorable_scenarios"] == 1
    assert flow["n_recall_unscorable_scenarios"] == 1
    assert flow["median_recall_pct"] == pytest.approx(20.0)
    assert summary.loc["benign_group_edge", "fpr_unit"] == "edge-windows"


def test_block_bootstrap_reports_unavailable_for_single_block():
    result = bootstrap_operating_intervals(
        np.array([0, 1]),
        np.array([0.0, 1.0]),
        0.5,
        np.array(["only", "only"]),
    )
    assert result["bootstrap_blocks"] == 1
    assert result["bootstrap_replicates"] == 0
    assert result["bootstrap_fpr_low"] is None


def test_group_windows_aggregate_edge_counts_and_volumes():
    frame = pd.DataFrame({
        "completion_timestamp": pd.to_datetime([
            "2026-01-01 00:00:01", "2026-01-01 00:00:05", "2026-01-01 00:01:01",
        ]),
        "SrcAddr": ["a", "a", "a"],
        "DstAddr": ["b", "b", "b"],
        "Proto": ["tcp", "tcp", "tcp"],
        "Dur": [1.0, 2.0, 3.0],
        "TotPkts": [2, 3, 4],
        "TotBytes": [10, 20, 30],
        "SrcBytes": [5, 10, 15],
        "sTos": [0, 0, 0],
        "dTos": [0, 0, 0],
        "label": [0, 1, 0],
    })
    groups = aggregate_group_windows(frame)
    assert groups["flow_count"].tolist() == [2, 1]
    assert groups["bytes_sum"].tolist() == [30, 30]
    assert groups["label"].tolist() == [1, 0]


def test_group_edge_score_flags_unseen_edge_above_supported_edge():
    support = pd.DataFrame({
        "SrcAddr": ["a", "a"],
        "DstAddr": ["b", "b"],
        "Proto": ["tcp", "tcp"],
        "flow_count": [1, 1],
        "bytes_sum": [10.0, 10.0],
        "packets_sum": [2.0, 2.0],
        "duration_sum": [1.0, 1.0],
        "label": [0, 0],
    })
    query = pd.DataFrame({
        "SrcAddr": ["a", "new"],
        "DstAddr": ["b", "edge"],
        "Proto": ["tcp", "udp"],
        "flow_count": [1, 1],
        "bytes_sum": [10.0, 10.0],
        "packets_sum": [2.0, 2.0],
        "duration_sum": [1.0, 1.0],
        "label": [0, 1],
    })
    scores = group_edge_scores(support, query)
    assert scores[1] > scores[0]
