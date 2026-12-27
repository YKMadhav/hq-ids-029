import numpy as np
import pandas as pd

from benchmark.ctu13_benchmark import (
    build_feature_frames,
    load_binary_flows,
    operational_metrics,
    threshold_at_fpr,
)
from benchmark.ctu13_multi_scenario_benchmark import (
    SCENARIOS,
    build_features,
    split_chronological,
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
