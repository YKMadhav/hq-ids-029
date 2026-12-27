import pandas as pd

from benchmark.fewshot_benchmark import (
    chronological_adaptation_splits,
    sample_labelled_shots,
)


def test_fewshot_windows_are_strictly_chronological():
    frame = pd.DataFrame({
        "timestamp": range(100),
        "label": [0] * 50 + [1] * 50,
        "x": range(100),
    })
    splits = chronological_adaptation_splits(frame)
    assert len(splits) == 5
    for train, adaptation, calibration, test in splits:
        assert train.timestamp.max() < adaptation.timestamp.min()
        assert adaptation.timestamp.max() < calibration.timestamp.min()
        assert calibration.timestamp.max() < test.timestamp.min()


def test_shot_sampling_preserves_balanced_labelled_targets():
    adaptation = pd.DataFrame({
        "timestamp": range(20),
        "label": [0] * 10 + [1] * 10,
        "x": range(20),
    })
    shots = sample_labelled_shots(adaptation, k=20, seed=42)
    assert len(shots) == 20
    assert shots.label.value_counts().to_dict() == {0: 10, 1: 10}
