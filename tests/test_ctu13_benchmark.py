import pytest
import numpy as np
import pandas as pd

from benchmark.ctu13_benchmark import (
    build_feature_frames,
    load_binary_flows,
    operational_metrics,
    threshold_at_fpr,
)
from benchmark.ctu13_multi_scenario_benchmark import (
    FAMILY_SCENARIOS,
    SCENARIOS,
    build_features,
    split_chronological,
)
from benchmark.ctu13_holdout_benchmark import (
    INPUT_MANIFEST,
    ScenarioFlows,
    archive_scenario_path,
    chronological_cut_indices,
    design_matrix,
    expected_models,
    exact_binomial_interval,
    fit_models,
    holdout_folds,
    operating_metrics,
    stratified_sample_indices,
    summarize_results,
    threshold_at_target_fpr,
)


def test_ctu13_binary_label_mapping(tmp_path):
    p = tmp_path / "ctu.csv"
    pd.DataFrame({
        "StartTime": ["2011/08/10 09:46:53.047277"] * 3,
        "Dur": [1.0, 2.0, 3.0],
        "TotPkts": [1, 2, 3],
        "TotBytes": [10, 20, 30],
        "SrcBytes": [5, 10, 15],
        "sTos": [0, 0, 0],
        "dTos": [0, 0, 0],
        "Proto": ["tcp", "udp", "tcp"],
        "Label": ["flow=Background", "flow=To-Botnet", "flow=From-Normal"],
    }).to_csv(p, index=False)
    frame = load_binary_flows(p)
    assert len(frame) == 2
    assert frame["label"].tolist() == [1, 0]


def test_ctu13_operating_point_metrics():
    y_true = np.r_[np.zeros(990, dtype=int), np.ones(10, dtype=int)]
    y_score = np.r_[np.zeros(989), np.ones(11)]
    threshold = 0.5
    metrics = operational_metrics(y_true, y_score, threshold)
    assert metrics["false_positive_rate"] == 1 / 990
    assert metrics["false_alerts_per_million_flows"] == 1_000_000 / 990


def test_ctu13_threshold_uses_benign_calibration_only():
    y = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.9, 1.0])
    threshold = threshold_at_fpr(y, scores, target_fpr=0.01)
    assert threshold >= 0.3


def test_ctu13_proto_categories_are_fit_rows_only():
    fit = pd.DataFrame({
        "Dur": [1.0, 2.0],
        "TotPkts": [1, 2],
        "TotBytes": [10, 20],
        "SrcBytes": [5, 10],
        "sTos": [0, 0],
        "dTos": [0, 0],
        "Proto": ["tcp", "udp"],
    })
    future = pd.DataFrame({
        "Dur": [3.0],
        "TotPkts": [3],
        "TotBytes": [30],
        "SrcBytes": [15],
        "sTos": [0],
        "dTos": [0],
        "Proto": ["icmp"],
    })
    fit_features, future_features = build_feature_frames(fit, future)
    assert fit_features.shape[1] == 8
    assert future_features.shape[1] == fit_features.shape[1]
    assert np.isfinite(future_features).all()


def test_ctu13_thirteen_capture_mapping_is_complete():
    assert set(SCENARIOS) == set(range(42, 55))
    assert SCENARIOS[42] == "capture20110810.binetflow"
    assert SCENARIOS[54] == "capture20110819.binetflow"


def test_ctu13_chronological_split_is_disjoint_and_ordered():
    frame = pd.DataFrame({
        "completion_timestamp": pd.to_datetime([
            "2011-08-10 09:00:00",
            "2011-08-10 10:00:00",
            "2011-08-10 11:00:00",
            "2011-08-10 12:00:00",
            "2011-08-10 13:00:00",
        ]),
        "Dur": [1.0] * 5,
    })
    fit, cal, test = split_chronological(frame)
    assert len(fit) == 3
    assert len(cal) == 1
    assert len(test) == 1
    assert fit["completion_timestamp"].max() < cal["completion_timestamp"].min()
    assert cal["completion_timestamp"].max() < test["completion_timestamp"].min()


def test_ctu13_time_ties_are_never_split():
    times = np.array([1, 1, 2, 2, 3, 4, 5, 5, 6, 7], dtype=np.int64)
    fit_end, calibration_end = chronological_cut_indices(times)
    assert (fit_end, calibration_end) == (6, 8)
    assert times[fit_end - 1] < times[fit_end]
    assert times[calibration_end - 1] < times[calibration_end]


def test_ctu13_leave_one_family_fold_excludes_every_scenario_in_family():
    folds = holdout_folds("leave_family")
    held = []
    for family, held_scenarios, train_scenarios in folds:
        held.extend(held_scenarios)
        assert set(held_scenarios).isdisjoint(train_scenarios)
        assert all(scenario in set(range(42, 55)) for scenario in held_scenarios)
        assert all(scenario not in FAMILY_SCENARIOS[family] for scenario in train_scenarios)
    assert sorted(held) == list(range(42, 55))


def test_ctu13_leave_one_scenario_folds_exclude_only_the_held_scenario():
    folds = holdout_folds("leave_scenario")
    assert len(folds) == 13
    for _, held, train in folds:
        assert len(held) == 1
        assert held[0] not in train
        assert set(train) == set(range(42, 55)) - set(held)


def test_ctu13_protocol_encoding_uses_training_vocabulary_only():
    data = ScenarioFlows(
        scenario=42,
        numeric=np.zeros((3, 6), dtype=np.float32),
        proto_codes=np.array([0, 1, 2], dtype=np.int16),
        proto_levels=("icmp", "tcp", "udp"),
        labels=np.array([0, 0, 1], dtype=np.uint8),
        completion_ns=np.array([1, 2, 3], dtype=np.int64),
        raw_rows=3,
        excluded_rows=0,
    )
    matrix = design_matrix(data, slice(0, 3), ("tcp", "udp"))
    assert matrix.shape == (3, 8)
    assert np.array_equal(matrix[:, -2:], [[0, 0], [1, 0], [0, 1]])


def test_ctu13_holdout_threshold_and_metrics_report_operating_point():
    y_calibration = np.array([0, 0, 0, 1, 1])
    calibration_scores = np.array([0.1, 0.2, 0.3, 9.0, 10.0])
    assert threshold_at_target_fpr(y_calibration, calibration_scores, 0.01) == 0.3

    y_test = np.r_[np.zeros(1000, dtype=np.uint8), np.ones(100, dtype=np.uint8)]
    scores = np.r_[np.zeros(998), np.ones(2), np.ones(80), np.zeros(20)]
    result = operating_metrics(y_test, scores, threshold=0.5)
    assert result["tp"] == 80
    assert result["fp"] == 2
    assert result["false_positive_rate"] == 0.002
    assert result["recall"] == 0.8
    assert result["false_alerts_per_million_normal"] == 2000
    assert result["false_alerts_per_million_test_flows"] == 2 * 1_000_000 / 1100
    assert result["fpr_ci95_low"] < result["false_positive_rate"] < result["fpr_ci95_high"]
    assert result["recall_ci95_low"] < result["recall"] < result["recall_ci95_high"]


def test_ctu13_fpr_gate_remains_scorable_without_botnet_test_flows():
    y_test = np.zeros(1000, dtype=np.uint8)
    scores = np.r_[np.zeros(998), np.ones(2)]
    result = operating_metrics(y_test, scores, threshold=0.5)
    assert result["false_positive_rate"] == 0.002
    assert result["fpr_ci95_low"] is not None
    assert result["recall"] is None
    assert result["recall_ci95_low"] is None


def test_ctu13_exact_binomial_interval_handles_zero_and_all_successes():
    low_zero, high_zero = exact_binomial_interval(0, 20)
    low_all, high_all = exact_binomial_interval(20, 20)
    assert low_zero == 0.0
    assert high_zero < 1.0
    assert low_all > 0.0
    assert high_all == 1.0


def test_ctu13_stratified_sample_is_fixed_seed_and_preserves_group_quotas():
    groups = np.r_[np.zeros(100, dtype=int), np.ones(50, dtype=int)]
    first = stratified_sample_indices(groups, limit=30, seed=42)
    second = stratified_sample_indices(groups, limit=30, seed=42)
    assert np.array_equal(first, second)
    assert np.count_nonzero(groups[first] == 0) == 20
    assert np.count_nonzero(groups[first] == 1) == 10


def test_ctu13_normal_only_models_receive_source_group_codes():
    rng = np.random.default_rng(42)
    y = np.r_[np.zeros(32, dtype=np.uint8), np.ones(32, dtype=np.uint8)]
    X = rng.normal(size=(len(y), 4)).astype(np.float32)
    X[y == 1, 0] += 1.0
    group_codes = np.r_[np.full(32, 84), np.full(32, 85)]
    models, row_counts, class_counts, fit_seconds = fit_models(
        X, y, group_codes, seed=42, supervised=np.arange(len(y))
    )
    assert set(expected_models()) == set(models)
    assert row_counts["1-NN-Normal-Distance"] == 32
    assert row_counts["RBF-OneClassSVM"] == 32
    assert class_counts["RBF-OneClassSVM"] == {"normal": 32, "botnet": 0}
    assert all(seconds >= 0 for seconds in fit_seconds.values())


def test_ctu13_holdout_source_is_explicitly_archive_extracted():
    raw = INPUT_MANIFEST.parents[1] / "datasets" / "raw" / "ctu13" / "extracted" / "capture20110810.binetflow"
    if not raw.exists():
        pytest.skip("raw CTU-13 capture is not stored in git")
    assert archive_scenario_path(42).as_posix().endswith(
        "/datasets/raw/ctu13/extracted/capture20110810.binetflow"
    )


def test_ctu13_input_manifest_covers_exact_archive_capture_mapping():
    import json

    manifest = json.loads(INPUT_MANIFEST.read_text())
    assert manifest["archive"]["sha256"] == "1f8daeca146131a368b432b2d8625de5e4429bce833f3e4cf4bea8312344ab7f"
    assert {entry["scenario"] for entry in manifest["captures"]} == set(range(42, 55))
    assert all(entry["path"].startswith("datasets/raw/ctu13/extracted/") for entry in manifest["captures"])


def test_ctu13_per_model_pass_gate_requires_11_scenarios_with_fpr_at_most_002():
    models = expected_models()
    rows = []
    for scenario in range(42, 55):
        for model in models:
            fpr = 0.002 if scenario < 53 else 0.003
            if model == "Logistic-Control" and scenario == 42:
                fpr = 0.003
            rows.append({
                "protocol": "leave_one_family_out",
                "scenario": scenario,
                "held_family": "Neris",
                "model": model,
                "status": "scored",
                "false_positive_rate": fpr,
                "recall": 0.5,
                "false_alerts_per_million_normal": fpr * 1_000_000,
                "false_alerts_per_million_test_flows": fpr * 500_000,
                "seed": 42,
                "source_archive_sha256": "archive",
                "input_manifest_sha256": "manifest",
            })
    summary, _, _ = summarize_results(pd.DataFrame(rows))
    model_results = summary.set_index("model")
    assert model_results.loc["RandomForest-Control", "scenarios_passing_fpr_gate"] == 11
    assert model_results.loc["RandomForest-Control", "passes_11_of_13_gate"]
    assert model_results.loc["Logistic-Control", "scenarios_passing_fpr_gate"] == 10
    assert not model_results.loc["Logistic-Control", "passes_11_of_13_gate"]


def test_ctu13_unavailable_family_recall_serializes_as_json_null():
    import json

    rows = [{
        "protocol": "leave_one_family_out",
        "scenario": 48,
        "held_family": "Sogou",
        "model": "RBF-OneClassSVM",
        "status": "scored",
        "false_positive_rate": 0.001,
        "recall": np.nan,
        "false_alerts_per_million_normal": 1000.0,
        "false_alerts_per_million_test_flows": 900.0,
        "seed": 42,
        "source_archive_sha256": "archive",
        "input_manifest_sha256": "manifest",
    }]
    _, family_summary, report = summarize_results(pd.DataFrame(rows))
    sogou = family_summary.iloc[0]
    assert sogou["macro_recall"] is None
    assert report["family_summary"][0]["macro_recall"] is None
    json.dumps(report, allow_nan=False)


def test_ctu13_multi_features_keep_fit_protocol_shape():
    fit = pd.DataFrame({
        "Dur": [1.0, 2.0],
        "TotPkts": [1, 2],
        "TotBytes": [10, 20],
        "SrcBytes": [5, 10],
        "sTos": [0, 0],
        "dTos": [0, 0],
        "Proto": ["tcp", "udp"],
    })
    future = pd.DataFrame({
        "Dur": [3.0],
        "TotPkts": [3],
        "TotBytes": [30],
        "SrcBytes": [15],
        "sTos": [0],
        "dTos": [0],
        "Proto": ["icmp"],
    })
    fit_features, future_features = build_features(fit, future)
    assert fit_features.shape == (2, 8)
    assert future_features.shape == (1, 8)
