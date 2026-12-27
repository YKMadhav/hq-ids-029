import numpy as np
import pandas as pd
import pytest

from benchmark.operational_benchmark import (
    chronological_splits,
    nearest_neighbor_scores,
    operational_metrics,
    threshold_at_fpr,
)


def test_chronological_splits_do_not_overlap_or_leak_backwards():
    frame = pd.DataFrame({
        "timestamp": np.arange(100),
        "label": [0] * 50 + [1] * 50,
        "x": np.arange(100),
    })
    splits = list(chronological_splits(
        frame,
        train_start_fraction=0.20,
        train_step_fraction=0.10,
        val_fraction=0.10,
        test_fraction=0.10,
        n_splits=5,
    ))
    assert len(splits) == 5
    previous_test_end = -1
    for train, val, test in splits:
        assert train["timestamp"].max() < val["timestamp"].min()
        assert val["timestamp"].max() < test["timestamp"].min()
        assert train["timestamp"].min() == 0
        assert val["timestamp"].min() >= previous_test_end
        previous_test_end = int(val["timestamp"].min())


def test_operating_point_metrics_at_one_percent():
    y_true = np.array([0] * 990 + [1] * 10)
    y_score = np.r_[np.r_[np.zeros(989), np.array([0.99])], np.ones(10)]
    threshold = 0.98
    metrics = operational_metrics(y_true, y_score, threshold)
    assert metrics["false_positive_rate"] == pytest.approx(1 / 990)
    assert metrics["false_alerts_per_million_flows"] == pytest.approx(1000000 / 990)
    assert metrics["recall"] == 1.0


def test_threshold_is_set_from_benign_validation_only():
    y_val = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.9, 1.0])
    threshold = threshold_at_fpr(y_val, scores, target_fpr=0.01)
    assert threshold >= 0.3


def test_metric_confusion_counts_add_to_test_size():
    y_true = np.array([0, 0, 1, 1])
    metrics = operational_metrics(y_true, np.array([0.1, 0.9, 0.2, 0.8]), 0.5)
    assert metrics["tp"] + metrics["fp"] + metrics["fn"] + metrics["tn"] == 4


def test_scores_equal_to_the_threshold_do_not_alarm():
    """A constant scorer (one-class training window) must not flag every flow."""
    y = np.array([0, 0, 1, 1])
    metrics = operational_metrics(y, np.zeros(4), 0.0)
    assert metrics["false_positive_rate"] == 0.0 and metrics["recall"] == 0.0


def test_nearest_neighbor_scores_are_distances_not_indices():
    train = np.array([[0.0], [10.0], [20.0]])
    val, test = nearest_neighbor_scores(train, np.array([[20.5]]), np.array([[3.0]]))
    assert val.tolist() == [0.5] and test.tolist() == [3.0]
