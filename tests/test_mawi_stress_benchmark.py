import numpy as np
import pandas as pd

from benchmark.mawi_stress_benchmark import (
    apply_synthetic_drift,
    chronological_stress_windows,
    mean_feature_ks,
)


def test_stress_windows_are_chronological_and_disjoint():
    frame = pd.DataFrame({
        "timestamp": range(100),
        "label": [0] * 50 + [1] * 50,
        "x": range(100),
    })
    windows = chronological_stress_windows(frame)
    assert len(windows) == 5
    previous_end = 49
    for train, calibration, test in windows:
        assert train.timestamp.max() < calibration.timestamp.min()
        assert calibration.timestamp.max() < test.timestamp.min()
        assert test.timestamp.min() > previous_end
        previous_end = int(test.timestamp.max())


def test_synthetic_drift_increases_distribution_shift():
    data = np.ones((100, 3))
    zero = apply_synthetic_drift(data, 0.0, 42)
    strong = apply_synthetic_drift(data, 1.0, 42)
    np.testing.assert_array_equal(zero, data)
    assert not np.array_equal(strong, data)
    assert mean_feature_ks(data, strong) > 0.0
