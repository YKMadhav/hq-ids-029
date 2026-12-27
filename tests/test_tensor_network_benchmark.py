import numpy as np
import pandas as pd

from benchmark.tensor_network_benchmark import (
    binned_benign_density_scores,
    mps_features,
    ttn_features,
)


def test_continuous_mps_and_ttn_accept_arbitrary_continuous_values():
    x = np.array([[-0.25, 0.10, 0.50, 0.90], [0.80, -0.90, 0.20, -0.40]])
    mps = mps_features(x, seed=7)
    ttn = ttn_features(x, seed=7)
    assert mps.shape == (2, 4)
    assert ttn.shape == (2, 4)
    assert np.isfinite(mps).all()
    assert np.isfinite(ttn).all()


def test_binned_density_scores_are_higher_for_benign_like_not_guaranteed():
    train_normal = np.array([[0.0, 0.0], [0.1, 0.1], [0.2, 0.2]])
    val = np.array([[0.1, 0.1], [2.0, 2.0]])
    test = np.array([[0.15, 0.15], [1.5, 1.5]])
    val_scores, test_scores = binned_benign_density_scores(train_normal, val, test)
    assert val_scores.shape == (2,)
    assert test_scores.shape == (2,)
    assert np.isfinite(val_scores).all()


def test_tensor_feature_maps_are_deterministic():
    x = np.linspace(-1.0, 1.0, 16).reshape(4, 4)
    np.testing.assert_array_equal(mps_features(x, seed=3), mps_features(x, seed=3))
    np.testing.assert_array_equal(ttn_features(x, seed=3), ttn_features(x, seed=3))
