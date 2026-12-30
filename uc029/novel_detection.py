"""Leakage-aware primitives for low-FPR CTU-13 novelty studies."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FLOW_COLUMNS = ("Dur", "TotPkts", "TotBytes", "SrcBytes", "sTos", "dTos")
EDGE_COLUMNS = ("SrcAddr", "DstAddr", "Proto")
TARGET_FPRS = (0.0001, 0.001, 0.01)


def chronological_split(
    frame: pd.DataFrame,
    timestamp_column: str = "completion_timestamp",
    fit_fraction: float = 0.60,
    calibration_fraction: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split sorted records without splitting equal timestamps."""
    if not 0 < fit_fraction < 1 or not 0 < calibration_fraction < 1:
        raise ValueError("split fractions must be in (0, 1)")
    if fit_fraction + calibration_fraction >= 1:
        raise ValueError("fit and calibration fractions must sum to less than one")
    timestamps = pd.to_datetime(frame[timestamp_column], errors="coerce")
    if timestamps.isna().any() or not timestamps.is_monotonic_increasing:
        raise ValueError("timestamps must be valid and sorted")
    n_rows = len(frame)
    if n_rows < 3:
        raise ValueError("at least three rows are required")
    group_ends = np.flatnonzero(timestamps.to_numpy()[1:] != timestamps.to_numpy()[:-1]) + 1
    boundaries = np.r_[0, group_ends, n_rows]
    candidates = boundaries[(boundaries > 0) & (boundaries < n_rows)]
    if len(candidates) < 2:
        raise ValueError("timestamp groups cannot form three non-empty partitions")
    fit_target = int(fit_fraction * n_rows)
    fit_end = int(min(candidates, key=lambda value: (abs(value - fit_target), value)))
    later = candidates[candidates > fit_end]
    if not len(later):
        raise ValueError("timestamp groups cannot form three non-empty partitions")
    cal_target = int((fit_fraction + calibration_fraction) * n_rows)
    cal_end = int(min(later, key=lambda value: (abs(value - cal_target), value)))
    return (
        frame.iloc[:fit_end].copy(),
        frame.iloc[fit_end:cal_end].copy(),
        frame.iloc[cal_end:].copy(),
    )


def split_by_group(
    frame: pd.DataFrame, group_column: str, held_out_groups: Sequence[object]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    held = set(held_out_groups)
    if not held:
        raise ValueError("at least one held-out group is required")
    mask = frame[group_column].isin(held)
    if not mask.any() or mask.all():
        raise ValueError("group split must leave non-empty fit and held-out partitions")
    return frame.loc[~mask].copy(), frame.loc[mask].copy()


def fixed_fpr_threshold(
    labels: np.ndarray, scores: np.ndarray, target_fpr: float
) -> float:
    """Choose a conservative empirical threshold using benign calibration scores."""
    y = np.asarray(labels)
    values = np.asarray(scores, dtype=float)
    if y.ndim != 1 or values.ndim != 1 or len(y) != len(values):
        raise ValueError("labels and scores must be equal-length vectors")
    if not 0 < target_fpr < 1 or not np.isfinite(values).all():
        raise ValueError("target_fpr must be in (0, 1) and scores must be finite")
    benign = values[y == 0]
    if not len(benign):
        raise ValueError("normal-only calibration interval is empty")
    max_false_positives = int(np.floor(target_fpr * len(benign)))
    ordered = np.sort(benign)
    if max_false_positives == 0:
        return float(np.nextafter(ordered[-1], np.inf))
    boundary = ordered[len(ordered) - max_false_positives - 1]
    return float(np.nextafter(boundary, np.inf))


def exact_binomial_interval(successes: int, trials: int, alpha: float = 0.05) -> tuple[float, float]:
    if trials <= 0 or successes < 0 or successes > trials:
        raise ValueError("binomial counts must satisfy 0 <= successes <= trials")
    lower = 0.0 if successes == 0 else float(
        beta.ppf(alpha / 2, successes, trials - successes + 1)
    )
    upper = 1.0 if successes == trials else float(
        beta.ppf(1 - alpha / 2, successes + 1, trials - successes)
    )
    return lower, upper


def _rate_interval(successes: int, trials: int) -> tuple[float | None, float | None]:
    if trials == 0:
        return None, None
    return exact_binomial_interval(successes, trials)


def bootstrap_operating_intervals(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    block_ids: np.ndarray,
    *,
    replicates: int = 500,
    seed: int = 42,
) -> dict[str, float | int | None]:
    """Percentile intervals from resampling whole time/capture blocks."""
    y = np.asarray(labels, dtype=np.uint8)
    predicted = np.asarray(scores, dtype=float) >= threshold
    blocks = np.asarray(block_ids)
    if y.ndim != 1 or len(y) != len(predicted) or len(y) != len(blocks):
        raise ValueError("labels, scores, and block ids must have equal lengths")
    if replicates < 1:
        raise ValueError("replicates must be positive")
    unique_blocks = np.unique(blocks)
    if len(unique_blocks) < 2:
        return {
            "bootstrap_fpr_low": None,
            "bootstrap_fpr_high": None,
            "bootstrap_recall_low": None,
            "bootstrap_recall_high": None,
            "bootstrap_blocks": int(len(unique_blocks)),
            "bootstrap_replicates": 0,
        }
    indices_by_block = [np.flatnonzero(blocks == block) for block in unique_blocks]
    rng = np.random.default_rng(seed)
    fprs: list[float] = []
    recalls: list[float] = []
    for _ in range(replicates):
        selected = rng.integers(0, len(indices_by_block), size=len(indices_by_block))
        sample = np.concatenate([indices_by_block[index] for index in selected])
        normal = y[sample] == 0
        attack = ~normal
        if normal.any():
            fprs.append(float(predicted[sample][normal].mean()))
        if attack.any():
            recalls.append(float(predicted[sample][attack].mean()))
    def bounds(values: list[float]) -> tuple[float | None, float | None]:
        if not values:
            return None, None
        low, high = np.quantile(values, [0.025, 0.975])
        return float(low), float(high)

    fpr_low, fpr_high = bounds(fprs)
    recall_low, recall_high = bounds(recalls)
    return {
        "bootstrap_fpr_low": fpr_low,
        "bootstrap_fpr_high": fpr_high,
        "bootstrap_recall_low": recall_low,
        "bootstrap_recall_high": recall_high,
        "bootstrap_blocks": int(len(unique_blocks)),
        "bootstrap_replicates": int(replicates),
    }


def operating_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    y = np.asarray(labels, dtype=np.uint8)
    predicted = np.asarray(scores, dtype=float) >= threshold
    if y.ndim != 1 or len(y) != len(predicted):
        raise ValueError("labels and scores must be equal-length vectors")
    normal = y == 0
    attack = y == 1
    fp = int(np.count_nonzero(predicted & normal))
    tp = int(np.count_nonzero(predicted & attack))
    n_normal = int(normal.sum())
    n_attack = int(attack.sum())
    fpr_low, fpr_high = _rate_interval(fp, n_normal)
    recall_low, recall_high = _rate_interval(tp, n_attack)
    return {
        "n_normal": n_normal,
        "n_attack": n_attack,
        "fp": fp,
        "tp": tp,
        "false_positive_rate": fp / n_normal if n_normal else None,
        "fpr_ci95_low": fpr_low,
        "fpr_ci95_high": fpr_high,
        "recall": tp / n_attack if n_attack else None,
        "recall_ci95_low": recall_low,
        "recall_ci95_high": recall_high,
    }


def transition_features(
    frame: pd.DataFrame,
    *,
    timestamp_column: str = "completion_timestamp",
    group_columns: Sequence[str] = EDGE_COLUMNS,
) -> pd.DataFrame:
    """Construct causal same-edge transitions; labels are copied, never features."""
    required = {timestamp_column, "label", *group_columns, *NUMERIC_FLOW_COLUMNS}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"missing transition columns: {sorted(missing)}")
    ordered = frame.sort_values(timestamp_column, kind="stable").copy()
    grouped = ordered.groupby(list(group_columns), sort=False, dropna=False)
    current = np.log1p(
        ordered.loc[:, NUMERIC_FLOW_COLUMNS]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(lower=0.0)
    )
    previous = grouped[list(NUMERIC_FLOW_COLUMNS)].shift(1)
    previous = np.log1p(previous.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(lower=0.0))
    delta = current.to_numpy() - previous.to_numpy()
    has_previous = grouped.cumcount().to_numpy() > 0
    timestamps = pd.to_datetime(ordered[timestamp_column])
    previous_time = grouped[timestamp_column].shift(1)
    gap = (timestamps - pd.to_datetime(previous_time)).dt.total_seconds().fillna(0).to_numpy()
    features = pd.DataFrame(
        np.column_stack((current.to_numpy(), delta, np.log1p(np.maximum(gap, 0)))),
        columns=[
            *(f"log1p_{column}" for column in NUMERIC_FLOW_COLUMNS),
            *(f"delta_log1p_{column}" for column in NUMERIC_FLOW_COLUMNS),
            "log1p_gap_seconds",
        ],
        index=ordered.index,
    )
    features["label"] = ordered["label"].to_numpy()
    features[timestamp_column] = timestamps.to_numpy()
    for column in group_columns:
        features[column] = ordered[column].to_numpy()
    if "family" in ordered:
        features["family"] = ordered["family"].to_numpy()
    return features.loc[has_previous].reset_index(drop=True)


def aggregate_group_windows(
    frame: pd.DataFrame,
    *,
    timestamp_column: str = "completion_timestamp",
    group_columns: Sequence[str] = EDGE_COLUMNS,
    window: str = "60s",
) -> pd.DataFrame:
    """Aggregate edge/window count and volume without using attack labels."""
    required = {timestamp_column, *group_columns, *NUMERIC_FLOW_COLUMNS, "label"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"missing aggregation columns: {sorted(missing)}")
    if not frame[timestamp_column].is_monotonic_increasing:
        frame = frame.sort_values(timestamp_column, kind="stable")
    values = frame.loc[:, NUMERIC_FLOW_COLUMNS].replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0.0)
    staged = frame.loc[:, [timestamp_column, "label", *group_columns]].copy()
    staged["window_start"] = pd.to_datetime(staged[timestamp_column]).dt.floor(window)
    staged["bytes"] = values["TotBytes"].to_numpy()
    staged["packets"] = values["TotPkts"].to_numpy()
    staged["duration"] = values["Dur"].to_numpy()
    keys = ["window_start", *group_columns]
    return staged.groupby(keys, dropna=False, sort=True).agg(
        flow_count=("label", "size"),
        bytes_sum=("bytes", "sum"),
        packets_sum=("packets", "sum"),
        duration_sum=("duration", "sum"),
        label=("label", "max"),
    ).reset_index()


def group_edge_scores(
    benign_training: pd.DataFrame, scored_groups: pd.DataFrame
) -> np.ndarray:
    """Score unseen/rare benign-supported edges plus group-volume departures."""
    if benign_training.empty:
        raise ValueError("benign grouped training support is empty")
    keys = list(EDGE_COLUMNS)
    support = benign_training.groupby(keys, dropna=False).size()
    total = int(support.sum())
    target_keys = pd.MultiIndex.from_frame(scored_groups[keys])
    counts = support.reindex(target_keys, fill_value=0).to_numpy(dtype=float)
    rarity = -np.log((counts + 1.0) / (total + len(support) + 1.0))

    numeric = ["flow_count", "bytes_sum", "packets_sum", "duration_sum"]
    center = benign_training[numeric].median().to_numpy(dtype=float)
    center_frame = benign_training[numeric]
    scale = (center_frame - center_frame.median()).abs().median().to_numpy(dtype=float)
    scale = np.where(np.isfinite(scale) & (scale > 1e-9), scale, 1.0)
    deviation = np.abs((scored_groups[numeric].to_numpy(dtype=float) - center) / scale)
    return rarity + np.log1p(np.nan_to_num(deviation, nan=0.0, posinf=0.0)).mean(axis=1)


def residualize_features(
    fit_features: np.ndarray,
    scored_features: np.ndarray,
    fit_groups: Sequence[object],
    scored_groups: Sequence[object],
    *,
    alpha: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove linearly predictable source/family signals using fit rows only."""
    x_fit = np.asarray(fit_features, dtype=float)
    x_scored = np.asarray(scored_features, dtype=float)
    g_fit = np.asarray(fit_groups).reshape(-1, 1)
    g_scored = np.asarray(scored_groups).reshape(-1, 1)
    if x_fit.ndim != 2 or x_scored.ndim != 2 or x_fit.shape[1] != x_scored.shape[1]:
        raise ValueError("feature arrays must be two-dimensional with matching columns")
    if len(x_fit) != len(g_fit) or len(x_scored) != len(g_scored):
        raise ValueError("each feature row must have one nuisance-group value")
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    nuisance_fit = encoder.fit_transform(g_fit)
    nuisance_scored = encoder.transform(g_scored)
    model = Ridge(alpha=alpha)
    model.fit(nuisance_fit, x_fit)
    return x_fit - model.predict(nuisance_fit), x_scored - model.predict(nuisance_scored)


def conformal_threshold(labels: np.ndarray, scores: np.ndarray, alpha: float) -> float:
    """Finite-sample upper-tail split-conformal threshold on benign calibration."""
    y = np.asarray(labels)
    values = np.asarray(scores, dtype=float)
    if not 0 < alpha < 1 or len(y) != len(values) or not np.isfinite(values).all():
        raise ValueError("invalid alpha, labels, or calibration scores")
    benign = np.sort(values[y == 0])
    if not len(benign):
        raise ValueError("normal-only calibration interval is empty")
    rank = int(np.ceil((len(benign) + 1) * (1 - alpha)))
    if rank > len(benign):
        return float(np.nextafter(benign[-1], np.inf))
    return float(np.nextafter(benign[max(rank - 1, 0)], np.inf))


def episode_delay_status(frame: pd.DataFrame) -> dict[str, object]:
    """Do not infer episode/delay metrics when labels lack episode identifiers."""
    if "episode_id" not in frame.columns or "completion_timestamp" not in frame.columns:
        return {
            "episode_delay_status": "unavailable_episode_identifiers",
            "episode_count": None,
            "median_detection_delay_seconds": None,
        }
    if not frame["episode_id"].notna().any():
        return {
            "episode_delay_status": "unavailable_episode_identifiers",
            "episode_count": None,
            "median_detection_delay_seconds": None,
        }
    return {
        "episode_delay_status": "not_implemented_for_grouped_labels",
        "episode_count": int(frame["episode_id"].nunique()),
        "median_detection_delay_seconds": None,
    }


def nearest_benign_distance(
    benign_training: np.ndarray,
    calibration_features: np.ndarray,
    test_features: np.ndarray,
    *,
    max_fit_rows: int = 10_000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Train a scaled nearest-neighbor baseline on benign rows only."""
    train = np.asarray(benign_training, dtype=float)
    if train.ndim != 2 or not len(train):
        raise ValueError("benign training features must be a non-empty matrix")
    if len(train) > max_fit_rows:
        rng = np.random.default_rng(seed)
        train = train[np.sort(rng.choice(len(train), max_fit_rows, replace=False))]
    scaler = StandardScaler().fit(train)
    model = NearestNeighbors(n_neighbors=1, algorithm="auto")
    model.fit(scaler.transform(train))
    calibration_score = model.kneighbors(scaler.transform(calibration_features))[0][:, 0]
    test_score = model.kneighbors(scaler.transform(test_features))[0][:, 0]
    return calibration_score, test_score
