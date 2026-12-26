"""Regression guards for the official-split tuning protocol."""

from pathlib import Path


REPO = Path(__file__).resolve().parents[1]


def test_tuning_does_not_pool_official_train_and_test_before_selection():
    source = (REPO / "classical" / "tune.py").read_text(encoding="utf-8")
    assert "pool = dedupe(pd.concat([tr, te]" not in source
    assert "pool = trd" in source
    assert "read solely after selection" in source


def test_tuning_marks_internal_holdout_as_non_official():
    source = (REPO / "classical" / "tune.py").read_text(encoding="utf-8")
    assert "protocol='A_train_internal'" in source
    assert "protocol='B_official'" in source
