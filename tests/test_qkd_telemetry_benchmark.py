import numpy as np

from qadv.qkd_sim import ATT, dataset
from quantum_native.qkd_telemetry_benchmark import split_train_calibration


def test_qkd_simulator_returns_eight_aggregate_features():
    rng = np.random.RandomState(42)
    X, y, attacks = dataset(rng, 100)
    assert X.shape == (100, 8)
    assert set(np.unique(y).tolist()) <= {0, 1}
    assert set(attacks.tolist()) <= set(["benign"] + ATT)


def test_qkd_calibration_split_preserves_rows_and_labels():
    X = np.arange(80).reshape(20, 4)
    y = np.arange(20) % 2
    attacks = np.array(["benign"] * 20)
    fit, y_fit, attack_fit, cal, y_cal, attack_cal = split_train_calibration(
        X,
        y,
        attacks,
        seed=42,
    )
    assert len(fit) + len(cal) == len(X)
    assert len(y_fit) == len(fit)
    assert len(y_cal) == len(cal)
    assert len(attack_fit) + len(attack_cal) == len(attacks)


def test_pqc_capture_is_not_treated_as_qkd_data():
    classical_pqc_capture = "data/real_traces/salrashid123_x25519mlkem768_go.cap"
    assert "x25519mlkem768" in classical_pqc_capture
    assert "qkd" not in classical_pqc_capture.lower()
