import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from benchmark.uc029_algorithm_followup import (
    FIXED_FPRS,
    ConformalRiskController,
    SourceConditionalBenignDensity,
    cluster_bootstrap,
    detection_delay,
    equal_budget_candidate_grids,
    fidelity_kernel_matrix,
    fixed_fpr_metrics,
    holm_adjust,
    leave_capture_out_indices,
    leave_source_out_indices,
    minimum_calibration_size,
    paired_seed_auc_gain,
    permute_group_ids,
    permute_labels,
    quantum_execution_metadata,
    select_benign_shots,
    tune_quantum_kernel_controls,
    validate_equal_tuning_budgets,
)


@pytest.mark.parametrize(
    ("target_fpr", "expected_minimum"),
    [(0.0001, 9999), (0.001, 999), (0.01, 99)],
)
def test_fixed_fpr_thresholds_use_normal_only_calibration_at_each_operating_point(
    target_fpr, expected_minimum
):
    assert target_fpr in FIXED_FPRS
    assert minimum_calibration_size(target_fpr) == expected_minimum
    calibration = np.arange(expected_minimum, dtype=float)
    test_scores = np.array([0.0, float(expected_minimum + 1)])
    labels = np.array([0, 1])
    result = fixed_fpr_metrics(calibration, test_scores, labels, target_fpr)
    assert result["threshold"] == calibration[-1]
    assert result["recall"] == 1.0
    assert result["realized_fpr"] == 0.0


def test_fixed_fpr_threshold_marks_underpowered_calibration_as_unresolvable():
    with pytest.raises(ValueError, match="cannot resolve target FPR"):
        fixed_fpr_metrics(np.arange(9998), np.array([0.0, 1.0]), np.array([0, 1]), 0.0001)


def test_fixed_fpr_metrics_preserves_unavailable_recall_when_test_has_no_attacks():
    result = fixed_fpr_metrics(
        np.arange(99, dtype=float),
        np.array([0.0, 100.0]),
        np.array([0, 0]),
        0.01,
    )
    assert result["realized_fpr"] == 0.5
    assert result["recall"] is None


def test_source_and_capture_splits_exclude_the_entire_held_out_group():
    ids = np.array(["a", "a", "b", "c", "c"])
    for split in (leave_source_out_indices, leave_capture_out_indices):
        train, held = split(ids, "b")
        assert set(ids[train]).isdisjoint(ids[held])
        assert ids[held].tolist() == ["b"]


def test_source_conditioned_density_uses_only_benign_target_support():
    rng = np.random.default_rng(4)
    source = rng.normal(0, 1, size=(100, 3))
    target_benign = rng.normal(2, 1, size=(20, 3))
    attack_rows = rng.normal(8, 1, size=(10, 3))
    labels = np.r_[np.zeros(20, dtype=int), np.ones(10, dtype=int)]
    shot_indices = select_benign_shots(labels, 5, seed=42)
    assert np.all(labels[shot_indices] == 0)
    placebo_labels = labels.copy()
    placebo_labels[placebo_labels == 1] = 9
    assert np.array_equal(
        shot_indices, select_benign_shots(placebo_labels, 5, seed=42)
    )

    model = SourceConditionalBenignDensity().fit(source, target_benign[:5])
    assert model.target_weight_ > 0
    assert model.score_target(target_benign[5:]).mean() < model.score_source(
        target_benign[5:]
    ).mean()
    assert np.isfinite(model.score_target(attack_rows)).all()


def test_label_and_source_placebos_preserve_marginals_but_shuffle_assignment():
    labels = np.array([0] * 70 + [1] * 30)
    sources = np.repeat(["s1", "s2", "s3", "s4"], 25)
    shuffled_labels = permute_labels(labels, seed=7)
    shuffled_sources = permute_group_ids(sources, seed=7)
    assert np.array_equal(np.bincount(shuffled_labels), np.bincount(labels))
    assert np.array_equal(np.unique(shuffled_sources, return_counts=True)[1],
                          np.unique(sources, return_counts=True)[1])
    assert not np.array_equal(shuffled_labels, labels)
    assert not np.array_equal(shuffled_sources, sources)


def test_shuffled_label_placebo_removes_a_synthetic_label_signal():
    rng = np.random.default_rng(17)
    y = np.r_[np.zeros(200, dtype=int), np.ones(200, dtype=int)]
    X = (y + rng.normal(0, 0.2, size=len(y))).reshape(-1, 1)
    shuffled = permute_labels(y, seed=29)
    train, test = train_test_split(
        np.arange(len(y)), test_size=0.4, random_state=5, stratify=shuffled
    )
    model = LogisticRegression().fit(X[train], shuffled[train])
    assert 0.4 < roc_auc_score(shuffled[test], model.predict_proba(X[test])[:, 1]) < 0.6


def test_shuffled_source_id_placebo_breaks_group_feature_alignment():
    values = np.r_[np.zeros(50), np.ones(50) * 10]
    sources = np.repeat(["source-a", "source-b"], 50)
    shuffled = permute_group_ids(sources, seed=11)
    original_gap = abs(values[sources == "source-a"].mean() -
                       values[sources == "source-b"].mean())
    shuffled_gap = abs(values[shuffled == "source-a"].mean() -
                       values[shuffled == "source-b"].mean())
    assert original_gap == 10.0
    assert shuffled_gap < 2.0


def test_conformal_wrapper_reports_realized_fpr_and_shift_failure():
    controller = ConformalRiskController(np.arange(999, dtype=float))
    test_scores = np.array([2000.0] * 100 + [0.0] * 100)
    labels = np.r_[np.zeros(100, dtype=int), np.ones(100, dtype=int)]
    result = controller.evaluate(test_scores, labels, target_fpr=0.001)
    assert result["status"] == "scored"
    assert result["realized_fpr"] == 1.0
    assert result["shift_failure"] is True
    assert result["exchangeability_assumed"] is True


def test_conformal_resolution_and_tie_handling_are_conservative():
    controller = ConformalRiskController(np.ones(999))
    assert controller.p_values(np.array([1.0, 2.0])).tolist() == [1.0, 0.001]
    result = ConformalRiskController(np.ones(998)).evaluate(
        np.array([2.0, 0.0]), np.array([0, 1]), target_fpr=0.001
    )
    assert result["status"] == "unresolvable_calibration"


def test_capture_cluster_bootstrap_resamples_units_not_rows():
    result = cluster_bootstrap(
        values=np.array([0.0, 0.0, 1.0]),
        group_ids=np.array(["capture-a", "capture-a", "capture-b"]),
        n_resamples=100,
        seed=3,
    )
    assert result["groups"] == 2
    assert result["estimate"] == 0.5
    assert result["unit_means"] == {"capture-a": 0.0, "capture-b": 1.0}
    assert result["lower"] <= result["estimate"] <= result["upper"]


def test_exact_fidelity_kernel_is_psd_symmetric_and_bounded():
    X = np.array([[0.0, 0.1], [0.5, -0.4], [1.0, 0.7]])
    K = fidelity_kernel_matrix(X, num_qubits=2)
    assert K.shape == (3, 3)
    assert np.allclose(K, K.T)
    assert np.allclose(np.diag(K), 1.0)
    assert np.linalg.eigvalsh(K).min() >= -1e-10
    assert np.all((K >= 0) & (K <= 1))


def test_quantum_kernel_enforces_qubit_and_point_budgets():
    with pytest.raises(ValueError, match="num_qubits"):
        fidelity_kernel_matrix(np.zeros((2, 2)), num_qubits=11)
    with pytest.raises(ValueError, match="simulation cap"):
        fidelity_kernel_matrix(np.zeros((2, 1)), np.zeros((2, 1)), max_points=3)


def test_fidelity_ocsvm_and_classical_controls_tune_equal_candidates():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(40, 2))
    y = np.r_[np.zeros(20, dtype=int), np.ones(20, dtype=int)]
    X[20:, 0] += 1.0
    fit = np.r_[np.arange(16), np.arange(20, 36)]
    validation = np.r_[np.arange(16, 20), np.arange(36, 40)]
    results = tune_quantum_kernel_controls(
        X[fit], y[fit], X[validation], y[validation], num_qubits=2, max_points=40
    )
    assert set(results) == {"fidelity_ocsvm", "rbf_svm", "rff_svm"}
    assert {item["tuning_candidates"] for item in results.values()} == {6}
    assert all(np.isfinite(item["score"](X[validation])).all() for item in results.values())
    assert validate_equal_tuning_budgets(equal_budget_candidate_grids()) == 6
    with pytest.raises(ValueError, match="budgets differ"):
        validate_equal_tuning_budgets({"a": [{"x": 1}], "b": [{"x": 1}, {"x": 2}]})


def test_quantum_execution_modes_remain_separate_and_never_claim_advantage():
    exact = quantum_execution_metadata("exact_simulation")
    shot = quantum_execution_metadata("shot_simulation", shots=1024)
    noisy = quantum_execution_metadata("noisy_simulation", shots=1024)
    hardware = quantum_execution_metadata("hardware", backend="device-1")
    assert len({exact["evidence_class"], shot["evidence_class"],
                noisy["evidence_class"], hardware["evidence_class"]}) == 4
    assert all(not item["quantum_advantage_claim"]
               for item in (exact, shot, noisy, hardware))
    with pytest.raises(ValueError, match="positive shot"):
        quantum_execution_metadata("shot_simulation")


def test_paired_auc_guard_requires_30_unique_seed_replicates():
    rng = np.random.default_rng(8)
    y = np.r_[np.zeros(50, dtype=int), np.ones(50, dtype=int)]
    baseline = rng.normal(size=(30, len(y)))
    stacked = baseline + y[None, :] * 0.2
    result = paired_seed_auc_gain(y, baseline, stacked, np.arange(30))
    assert result["mean_paired_auc_gain"] > 0
    assert result["guard_passed"] is (result["mean_paired_auc_gain"] >= 0.002)
    with pytest.raises(ValueError, match="exactly 30"):
        paired_seed_auc_gain(y, baseline[:29], stacked[:29], np.arange(29))


def test_holm_adjustment_is_monotone_and_preserves_input_order():
    adjusted = holm_adjust(np.array([0.03, 0.001, 0.02]))
    assert adjusted.tolist() == pytest.approx([0.04, 0.003, 0.04])


def test_detection_delay_is_unavailable_without_episode_ids():
    episodes = pd.DataFrame({"onset_time": ["2026-01-01T00:00:00Z"]})
    alerts = pd.DataFrame({"alert_time": ["2026-01-01T00:00:03Z"]})
    assert detection_delay(episodes, alerts)["status"] == "unavailable"


def test_detection_delay_uses_episode_match_and_alert_after_onset():
    episodes = pd.DataFrame({
        "episode_id": ["e1", "e2"],
        "onset_time": ["2026-01-01T00:00:00Z", "2026-01-01T00:00:10Z"],
    })
    alerts = pd.DataFrame({
        "episode_id": ["e1", "e2", "e1"],
        "alert_time": [
            "2026-01-01T00:00:05Z",
            "2026-01-01T00:00:09Z",
            "2026-01-01T00:00:08Z",
        ],
    })
    result = detection_delay(episodes, alerts)
    assert result["status"] == "scored"
    assert result["per_episode_delay_seconds"] == [5.0, None]
    assert result["median_delay_seconds"] == 5.0
