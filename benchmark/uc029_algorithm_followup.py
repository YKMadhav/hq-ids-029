"""Reusable, leakage-aware helpers for the UC-029 algorithm follow-up.

These helpers do not load data or write results. Callers own split provenance,
input validation, and recording the execution mode for quantum experiments.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import ceil, log
from typing import Any

import numpy as np
from scipy.stats import ttest_rel
from sklearn.covariance import LedoitWolf
from sklearn.kernel_approximation import RBFSampler
from sklearn.metrics import roc_auc_score
from sklearn.svm import OneClassSVM, SVC

FIXED_FPRS = (0.0001, 0.001, 0.01)
MAX_KERNEL_POINTS = 3_000
MAX_QUBITS = 10
PAIRED_SEED_COUNT = 30


def _as_matrix(values: np.ndarray, name: str) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty two-dimensional array")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} must contain only finite values")
    return matrix


def _validate_binary_labels(labels: np.ndarray, expected_rows: int) -> np.ndarray:
    y = np.asarray(labels)
    if y.ndim != 1 or y.shape != (expected_rows,) or not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("labels must be a binary vector aligned with rows")
    return y.astype(np.uint8, copy=False)


def leave_group_out_indices(
    group_ids: np.ndarray, held_out_group: Any
) -> tuple[np.ndarray, np.ndarray]:
    groups = np.asarray(group_ids)
    if groups.ndim != 1 or len(groups) == 0:
        raise ValueError("group_ids must be a non-empty one-dimensional array")
    if pd_is_null(groups).any():
        raise ValueError("group_ids cannot contain missing values")
    held_out = groups == held_out_group
    if not held_out.any() or held_out.all():
        raise ValueError("held_out_group must identify a non-empty proper subset")
    return np.flatnonzero(~held_out), np.flatnonzero(held_out)


def pd_is_null(values: np.ndarray) -> np.ndarray:
    """Null check without importing pandas into this numerical module."""
    return np.asarray([value is None or value != value for value in values], dtype=bool)


def leave_source_out_indices(
    source_ids: np.ndarray, held_out_source: Any
) -> tuple[np.ndarray, np.ndarray]:
    return leave_group_out_indices(source_ids, held_out_source)


def leave_capture_out_indices(
    capture_ids: np.ndarray, held_out_capture: Any
) -> tuple[np.ndarray, np.ndarray]:
    return leave_group_out_indices(capture_ids, held_out_capture)


def select_benign_shots(
    labels: np.ndarray,
    shot_count: int,
    seed: int,
    benign_label: int = 0,
) -> np.ndarray:
    """Select only benign support indices; attack labels are never returned."""
    y = np.asarray(labels)
    if y.ndim != 1 or shot_count < 1:
        raise ValueError("labels must be one-dimensional and shot_count positive")
    benign = np.flatnonzero(y == benign_label)
    if len(benign) < shot_count:
        raise ValueError("not enough benign target rows for the requested shots")
    return np.sort(
        np.random.default_rng(seed).choice(benign, size=shot_count, replace=False)
    )


def permute_labels(labels: np.ndarray, seed: int) -> np.ndarray:
    labels = np.asarray(labels)
    if labels.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    return np.random.default_rng(seed).permutation(labels)


def permute_group_ids(group_ids: np.ndarray, seed: int) -> np.ndarray:
    group_ids = np.asarray(group_ids)
    if group_ids.ndim != 1:
        raise ValueError("group_ids must be one-dimensional")
    return np.random.default_rng(seed).permutation(group_ids)


@dataclass
class _GaussianDensity:
    mean: np.ndarray
    precision: np.ndarray
    log_determinant: float

    @classmethod
    def fit(cls, values: np.ndarray) -> "_GaussianDensity":
        matrix = _as_matrix(values, "benign features")
        if len(matrix) < 2:
            raise ValueError("at least two benign rows are required to fit density")
        estimator = LedoitWolf().fit(matrix)
        sign, log_determinant = np.linalg.slogdet(estimator.covariance_)
        if sign <= 0 or not np.isfinite(log_determinant):
            raise ValueError("benign covariance is not positive definite")
        return cls(
            mean=estimator.location_,
            precision=estimator.precision_,
            log_determinant=float(log_determinant),
        )

    @classmethod
    def from_moments(cls, mean: np.ndarray, covariance: np.ndarray) -> "_GaussianDensity":
        covariance = np.asarray(covariance, dtype=np.float64)
        covariance = covariance + np.eye(len(mean)) * 1e-8
        sign, log_determinant = np.linalg.slogdet(covariance)
        if sign <= 0 or not np.isfinite(log_determinant):
            raise ValueError("adapted benign covariance is not positive definite")
        return cls(
            mean=np.asarray(mean, dtype=np.float64),
            precision=np.linalg.inv(covariance),
            log_determinant=float(log_determinant),
        )

    def score_samples(self, values: np.ndarray) -> np.ndarray:
        matrix = _as_matrix(values, "scoring features")
        centered = matrix - self.mean
        mahalanobis = np.einsum("ij,jk,ik->i", centered, self.precision, centered)
        return 0.5 * (
            mahalanobis + self.log_determinant + len(self.mean) * log(2.0 * np.pi)
        )


class SourceConditionalBenignDensity:
    """Source benign density with a shrinkage update from target benign shots.

    Target adaptation accepts feature rows only, not target labels. Target attack
    labels therefore cannot enter fitting or model selection through this API.
    """

    def __init__(self, prior_strength: float = 20.0):
        if prior_strength <= 0:
            raise ValueError("prior_strength must be positive")
        self.prior_strength = float(prior_strength)
        self.source_model_: _GaussianDensity | None = None
        self.target_model_: _GaussianDensity | None = None
        self.target_weight_: float | None = None

    def fit(
        self, source_benign: np.ndarray, target_benign_shots: np.ndarray
    ) -> "SourceConditionalBenignDensity":
        source = _as_matrix(source_benign, "source_benign")
        target = _as_matrix(target_benign_shots, "target_benign_shots")
        if source.shape[1] != target.shape[1]:
            raise ValueError("source and target feature dimensions must match")
        if len(source) < 2 or len(target) < 2:
            raise ValueError("source and target benign data each need at least two rows")
        self.source_model_ = _GaussianDensity.fit(source)
        target_model = _GaussianDensity.fit(target)
        weight = min(0.75, len(target) / (len(target) + self.prior_strength))
        source_covariance = np.linalg.inv(self.source_model_.precision)
        target_covariance = np.linalg.inv(target_model.precision)
        mean_delta = target_model.mean - self.source_model_.mean
        covariance = (
            (1.0 - weight) * source_covariance
            + weight * target_covariance
            + weight * (1.0 - weight) * np.outer(mean_delta, mean_delta)
        )
        mean = (1.0 - weight) * self.source_model_.mean + weight * target_model.mean
        self.target_model_ = _GaussianDensity.from_moments(mean, covariance)
        self.target_weight_ = float(weight)
        return self

    def score_source(self, values: np.ndarray) -> np.ndarray:
        if self.source_model_ is None:
            raise RuntimeError("fit must be called before scoring")
        return self.source_model_.score_samples(values)

    def score_target(self, values: np.ndarray) -> np.ndarray:
        if self.target_model_ is None:
            raise RuntimeError("fit must be called before scoring")
        return self.target_model_.score_samples(values)


def minimum_calibration_size(target_fpr: float) -> int:
    if not 0.0 < target_fpr < 1.0:
        raise ValueError("target_fpr must be strictly between 0 and 1")
    return ceil(1.0 / target_fpr) - 1


def fixed_fpr_threshold(normal_calibration_scores: np.ndarray, target_fpr: float) -> float:
    """Finite-sample conservative upper-tail threshold from benign scores only."""
    scores = np.asarray(normal_calibration_scores, dtype=np.float64)
    if scores.ndim != 1 or len(scores) == 0 or not np.isfinite(scores).all():
        raise ValueError("normal calibration scores must be a finite non-empty vector")
    if len(scores) < minimum_calibration_size(target_fpr):
        raise ValueError(
            f"{len(scores)} calibration normals cannot resolve target FPR "
            f"{target_fpr:g}; need at least {minimum_calibration_size(target_fpr)}"
        )
    rank = ceil((len(scores) + 1) * (1.0 - target_fpr))
    return float(np.sort(scores)[rank - 1])


def fixed_fpr_metrics(
    normal_calibration_scores: np.ndarray,
    test_scores: np.ndarray,
    test_labels: np.ndarray,
    target_fpr: float,
) -> dict[str, float | int | None]:
    scores = np.asarray(test_scores, dtype=np.float64)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("test_scores must be finite and one-dimensional")
    labels = _validate_binary_labels(test_labels, len(scores))
    if labels.shape != scores.shape:
        raise ValueError("test_scores and test_labels must be one-dimensional and aligned")
    threshold = fixed_fpr_threshold(normal_calibration_scores, target_fpr)
    alerts = scores > threshold
    normal = labels == 0
    attack = labels == 1
    if not normal.any():
        raise ValueError("test data must contain benign rows")
    false_positives = int(np.count_nonzero(alerts & normal))
    true_positives = int(np.count_nonzero(alerts & attack))
    return {
        "target_fpr": float(target_fpr),
        "threshold": threshold,
        "calibration_normals": int(len(normal_calibration_scores)),
        "test_normals": int(normal.sum()),
        "test_attacks": int(attack.sum()),
        "false_positives": false_positives,
        "true_positives": true_positives,
        "realized_fpr": false_positives / int(normal.sum()),
        "recall": true_positives / int(attack.sum()) if attack.any() else None,
        "false_alerts_per_million_normal": false_positives * 1_000_000 / int(normal.sum()),
    }


class ConformalRiskController:
    """Normal-only split-conformal alert wrapper around any fixed scorer.

    The finite-sample marginal guarantee requires exchangeability between
    calibration normals and future benign examples. Capture/time/label shift
    can break that guarantee; callers must report realized holdout FPR.
    """

    def __init__(self, calibration_scores: np.ndarray):
        scores = np.asarray(calibration_scores, dtype=np.float64)
        if scores.ndim != 1 or len(scores) == 0 or not np.isfinite(scores).all():
            raise ValueError("calibration_scores must be a finite non-empty vector")
        self.calibration_scores_ = np.sort(scores)

    def p_values(self, scores: np.ndarray) -> np.ndarray:
        test_scores = np.asarray(scores, dtype=np.float64)
        if test_scores.ndim != 1 or not np.isfinite(test_scores).all():
            raise ValueError("scores must be a finite one-dimensional vector")
        first_ge = np.searchsorted(self.calibration_scores_, test_scores, side="left")
        count_ge = len(self.calibration_scores_) - first_ge
        return (count_ge + 1) / (len(self.calibration_scores_) + 1)

    def evaluate(
        self, test_scores: np.ndarray, test_labels: np.ndarray, target_fpr: float
    ) -> dict[str, float | int | bool | str]:
        scores = np.asarray(test_scores, dtype=np.float64)
        if scores.ndim != 1 or not np.isfinite(scores).all():
            raise ValueError("test_scores must be finite and one-dimensional")
        labels = _validate_binary_labels(test_labels, len(scores))
        if labels.shape != scores.shape:
            raise ValueError("test_scores and test_labels must be one-dimensional and aligned")
        if len(self.calibration_scores_) < minimum_calibration_size(target_fpr):
            return {
                "status": "unresolvable_calibration",
                "target_fpr": float(target_fpr),
                "calibration_normals": int(len(self.calibration_scores_)),
                "minimum_calibration_normals": minimum_calibration_size(target_fpr),
            }
        alerts = self.p_values(scores) <= target_fpr
        normal = labels == 0
        attack = labels == 1
        if not normal.any():
            raise ValueError("test data must contain benign rows")
        false_positives = int(np.count_nonzero(alerts & normal))
        true_positives = int(np.count_nonzero(alerts & attack))
        realized_fpr = false_positives / int(normal.sum())
        return {
            "status": "scored",
            "target_fpr": float(target_fpr),
            "calibration_normals": int(len(self.calibration_scores_)),
            "test_normals": int(normal.sum()),
            "test_attacks": int(attack.sum()),
            "false_positives": false_positives,
            "true_positives": true_positives,
            "realized_fpr": realized_fpr,
            "recall": true_positives / int(attack.sum()) if attack.any() else None,
            "shift_failure": realized_fpr > target_fpr,
            "exchangeability_assumed": True,
        }


def cluster_bootstrap(
    values: np.ndarray,
    group_ids: np.ndarray,
    n_resamples: int = 2_000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Bootstrap independent groups (e.g. captures), not flow rows or seeds."""
    metric = np.asarray(values, dtype=np.float64)
    groups = np.asarray(group_ids)
    if metric.ndim != 1 or groups.shape != metric.shape or len(metric) == 0:
        raise ValueError("values and group_ids must be aligned non-empty vectors")
    if not np.isfinite(metric).all() or pd_is_null(groups).any():
        raise ValueError("values must be finite and groups non-missing")
    if n_resamples < 1 or not 0.0 < confidence < 1.0:
        raise ValueError("n_resamples must be positive and confidence in (0, 1)")
    unique, inverse = np.unique(groups, return_inverse=True)
    if len(unique) < 2:
        raise ValueError("at least two independent groups are required")
    group_means = np.array([metric[inverse == i].mean() for i in range(len(unique))])
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(unique), size=(n_resamples, len(unique)))
    estimates = group_means[samples].mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    return {
        "estimate": float(group_means.mean()),
        "lower": float(np.quantile(estimates, tail)),
        "upper": float(np.quantile(estimates, 1.0 - tail)),
        "groups": int(len(unique)),
        "resamples": int(n_resamples),
        "unit_means": {str(group): float(group_means[i]) for i, group in enumerate(unique)},
    }


def fidelity_kernel_matrix(
    X: np.ndarray,
    Y: np.ndarray | None = None,
    *,
    num_qubits: int = 6,
    max_points: int = MAX_KERNEL_POINTS,
) -> np.ndarray:
    """Exact Ry angle-embedding fidelity kernel; this is simulation, not hardware.

    The kernel is ``prod_j cos((x_j-y_j)/2)^2``. The implementation uses
    real-valued amplitudes and is bounded to q<=10 and a few thousand points.
    """
    x = _as_matrix(X, "X")
    y = x if Y is None else _as_matrix(Y, "Y")
    if num_qubits < 1 or num_qubits > MAX_QUBITS:
        raise ValueError(f"num_qubits must be between 1 and {MAX_QUBITS}")
    if x.shape[1] > num_qubits or y.shape[1] > num_qubits:
        raise ValueError("feature dimension cannot exceed num_qubits")
    if x.shape[1] != y.shape[1]:
        raise ValueError("X and Y must have the same feature dimension")
    if max_points < 1 or max_points > MAX_KERNEL_POINTS:
        raise ValueError(f"max_points cannot exceed {MAX_KERNEL_POINTS}")
    if len(x) + (0 if Y is None else len(y)) > max_points:
        raise ValueError(f"kernel input exceeds the {max_points}-point simulation cap")
    kernel = np.ones((len(x), len(y)), dtype=np.float64)
    for feature in range(x.shape[1]):
        delta = (x[:, feature, None] - y[None, :, feature]) / 2.0
        kernel *= np.cos(delta) ** 2
    if Y is None:
        np.fill_diagonal(kernel, 1.0)
    return np.clip(kernel, 0.0, 1.0)


def equal_budget_candidate_grids() -> dict[str, list[dict[str, float | int]]]:
    """Six frozen candidates per arm; callers tune only on source validation."""
    c_values = (0.1, 1.0, 10.0)
    gamma_values = (0.01, 0.1)
    return {
        "fidelity_ocsvm": [{"nu": nu} for nu in (0.001, 0.005, 0.01, 0.05, 0.1, 0.2)],
        "rbf_svm": [
            {"C": C, "gamma": gamma}
            for C, gamma in product(c_values, gamma_values)
        ],
        "rff_svm": [
            {"C": C, "gamma": gamma, "n_components": 512}
            for C, gamma in product(c_values, gamma_values)
        ],
    }


def validate_equal_tuning_budgets(
    candidate_grids: dict[str, list[dict[str, Any]]]
) -> int:
    if not candidate_grids or any(not grid for grid in candidate_grids.values()):
        raise ValueError("each tuning arm must have at least one candidate")
    budgets = {name: len(grid) for name, grid in candidate_grids.items()}
    if len(set(budgets.values())) != 1:
        raise ValueError(f"tuning budgets differ by arm: {budgets}")
    return next(iter(budgets.values()))


def _candidate_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(y_true, scores))


def tune_quantum_kernel_controls(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    *,
    num_qubits: int = 6,
    seed: int = 42,
    max_points: int = MAX_KERNEL_POINTS,
) -> dict[str, dict[str, Any]]:
    """Tune exact fidelity OCSVM, RBF-SVM and RFF-SVM on identical source folds."""
    x_fit = _as_matrix(X_fit, "X_fit")
    x_val = _as_matrix(X_validation, "X_validation")
    y = _validate_binary_labels(y_fit, len(x_fit))
    y_val = _validate_binary_labels(y_validation, len(x_val))
    if len(np.unique(y)) != 2 or len(np.unique(y_val)) != 2:
        raise ValueError("fit and validation partitions must contain both labels")
    if len(x_fit) + len(x_val) > max_points:
        raise ValueError("fit plus validation rows exceed the simulation point cap")
    grids = equal_budget_candidate_grids()
    budget = validate_equal_tuning_budgets(grids)
    normal = np.flatnonzero(y == 0)
    if len(normal) < 2:
        raise ValueError("fidelity OCSVM requires at least two benign fit rows")

    K_normal = fidelity_kernel_matrix(
        x_fit[normal], num_qubits=num_qubits, max_points=max_points
    )
    K_validation = fidelity_kernel_matrix(
        x_fit[normal],
        x_val,
        num_qubits=num_qubits,
        max_points=max_points,
    ).T
    results: dict[str, dict[str, Any]] = {}

    ocsvm_candidates = []
    for config in grids["fidelity_ocsvm"]:
        model = OneClassSVM(kernel="precomputed", nu=float(config["nu"]))
        model.fit(K_normal)
        scores = -model.decision_function(K_validation).ravel()
        ocsvm_candidates.append((_candidate_auc(y_val, scores), config, model))
    best_auc, best_config, _ = max(ocsvm_candidates, key=lambda item: item[0])
    best_model = OneClassSVM(kernel="precomputed", nu=float(best_config["nu"]))
    K_all_normals = fidelity_kernel_matrix(
        x_fit[normal], num_qubits=num_qubits, max_points=max_points
    )
    best_model.fit(K_all_normals)
    results["fidelity_ocsvm"] = {
        "config": best_config,
        "validation_auc": float(best_auc),
        "tuning_candidates": budget,
        "model": best_model,
        "score": lambda values, model=best_model, fit=x_fit[normal]: -model.decision_function(
            fidelity_kernel_matrix(
                fit, values, num_qubits=num_qubits, max_points=max_points
            ).T
        ).ravel(),
    }

    rbf_candidates = []
    for config in grids["rbf_svm"]:
        model = SVC(
            kernel="rbf",
            C=float(config["C"]),
            gamma=float(config["gamma"]),
            class_weight="balanced",
        )
        model.fit(x_fit, y)
        scores = model.decision_function(x_val)
        rbf_candidates.append((_candidate_auc(y_val, scores), config, model))
    best_auc, best_config, _ = max(rbf_candidates, key=lambda item: item[0])
    best_model = SVC(
        kernel="rbf",
        C=float(best_config["C"]),
        gamma=float(best_config["gamma"]),
        class_weight="balanced",
    ).fit(x_fit, y)
    results["rbf_svm"] = {
        "config": best_config,
        "validation_auc": float(best_auc),
        "tuning_candidates": budget,
        "model": best_model,
        "score": best_model.decision_function,
    }

    rff_candidates = []
    for candidate_index, config in enumerate(grids["rff_svm"]):
        transform = RBFSampler(
            gamma=float(config["gamma"]),
            n_components=int(config["n_components"]),
            random_state=seed + candidate_index,
        )
        X_fit_rff = transform.fit_transform(x_fit)
        model = SVC(
            kernel="linear",
            C=float(config["C"]),
            class_weight="balanced",
        ).fit(X_fit_rff, y)
        scores = model.decision_function(transform.transform(x_val))
        rff_candidates.append((_candidate_auc(y_val, scores), config, transform, model))
    best_auc, best_config, _, _ = max(rff_candidates, key=lambda item: item[0])
    best_transform = RBFSampler(
        gamma=float(best_config["gamma"]),
        n_components=int(best_config["n_components"]),
        random_state=seed + grids["rff_svm"].index(best_config),
    )
    X_fit_rff = best_transform.fit_transform(x_fit)
    best_model = SVC(
        kernel="linear",
        C=float(best_config["C"]),
        class_weight="balanced",
    ).fit(X_fit_rff, y)
    results["rff_svm"] = {
        "config": best_config,
        "validation_auc": float(best_auc),
        "tuning_candidates": budget,
        "model": best_model,
        "score": lambda values, model=best_model, transformer=best_transform: model.decision_function(
            transformer.transform(values)
        ),
    }
    return results


def fit_xgboost_quantum_stack(
    X_fit: np.ndarray,
    quantum_expectations_fit: np.ndarray,
    y_fit: np.ndarray,
    X_eval: np.ndarray,
    quantum_expectations_eval: np.ndarray,
    *,
    seed: int,
    n_estimators: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Return paired baseline-XGBoost and XGBoost+quantum-expectation scores."""
    from xgboost import XGBClassifier

    X = _as_matrix(X_fit, "X_fit")
    X_eval = _as_matrix(X_eval, "X_eval")
    Q = _as_matrix(quantum_expectations_fit, "quantum_expectations_fit")
    Q_eval = _as_matrix(quantum_expectations_eval, "quantum_expectations_eval")
    y = _validate_binary_labels(y_fit, len(X))
    if Q.shape[0] != len(X) or Q_eval.shape[0] != len(X_eval) or Q.shape[1] != Q_eval.shape[1]:
        raise ValueError("quantum expectation rows/columns must align with features")
    if n_estimators < 1:
        raise ValueError("n_estimators must be positive")
    params = {
        "n_estimators": n_estimators,
        "max_depth": 3,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "n_jobs": 1,
        "random_state": seed,
    }
    baseline = XGBClassifier(**params).fit(X, y)
    stacked = XGBClassifier(**params).fit(np.column_stack([X, Q]), y)
    return baseline.predict_proba(X_eval)[:, 1], stacked.predict_proba(
        np.column_stack([X_eval, Q_eval])
    )[:, 1]


def paired_seed_auc_gain(
    y_true: np.ndarray,
    baseline_scores: np.ndarray,
    stacked_scores: np.ndarray,
    seeds: np.ndarray,
    *,
    minimum_gain: float = 0.002,
    expected_seeds: int = PAIRED_SEED_COUNT,
) -> dict[str, Any]:
    """Paired per-seed AUC comparison; seeds are not independent data units."""
    y = np.asarray(y_true)
    baseline = np.asarray(baseline_scores, dtype=np.float64)
    stacked = np.asarray(stacked_scores, dtype=np.float64)
    seed_values = np.asarray(seeds)
    if baseline.ndim != 2 or stacked.shape != baseline.shape:
        raise ValueError("score arrays must be aligned (n_seeds, n_rows) matrices")
    if baseline.shape != (expected_seeds, len(y)) or seed_values.shape != (expected_seeds,):
        raise ValueError(f"exactly {expected_seeds} paired seeds and aligned rows are required")
    if len(np.unique(seed_values)) != expected_seeds:
        raise ValueError("seed identifiers must be unique")
    if y.ndim != 1 or len(np.unique(y)) != 2:
        raise ValueError("AUC requires both classes in the evaluation labels")
    if not np.isfinite(baseline).all() or not np.isfinite(stacked).all():
        raise ValueError("score arrays must be finite")
    baseline_auc = np.array([roc_auc_score(y, row) for row in baseline])
    stacked_auc = np.array([roc_auc_score(y, row) for row in stacked])
    gains = stacked_auc - baseline_auc
    if np.allclose(gains, gains[0]):
        p_value = 0.0 if gains[0] != 0.0 else 1.0
    else:
        p_value = float(ttest_rel(stacked_auc, baseline_auc).pvalue)
    mean_gain = float(gains.mean())
    return {
        "seeds": seed_values.astype(int).tolist(),
        "baseline_auc_by_seed": baseline_auc.tolist(),
        "stacked_auc_by_seed": stacked_auc.tolist(),
        "paired_auc_gain_by_seed": gains.tolist(),
        "mean_paired_auc_gain": mean_gain,
        "paired_p_value": p_value,
        "minimum_gain_guard": float(minimum_gain),
        "guard_passed": mean_gain >= minimum_gain,
        "claim_eligible_before_multiplicity": mean_gain >= minimum_gain and p_value < 0.05,
    }


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    values = np.asarray(p_values, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("p_values must be a non-empty one-dimensional array")
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("p_values must be finite and in [0, 1]")
    order = np.argsort(values)
    adjusted_sorted = np.maximum.accumulate(
        np.minimum(1.0, (len(values) - np.arange(len(values))) * values[order])
    )
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    return adjusted


def quantum_execution_metadata(
    execution_mode: str, *, shots: int | None = None, backend: str | None = None
) -> dict[str, Any]:
    modes = {
        "exact_simulation": "exact_statevector_simulation",
        "shot_simulation": "finite_shot_simulation",
        "noisy_simulation": "noisy_finite_shot_simulation",
        "hardware": "hardware_execution",
    }
    if execution_mode not in modes:
        raise ValueError(f"unsupported execution mode: {execution_mode}")
    if execution_mode in {"shot_simulation", "noisy_simulation"} and (
        shots is None or shots < 1
    ):
        raise ValueError("shot and noisy simulations require a positive shot count")
    if execution_mode == "hardware" and not backend:
        raise ValueError("hardware execution requires a named backend")
    return {
        "execution_mode": execution_mode,
        "evidence_class": modes[execution_mode],
        "shots": shots,
        "backend": backend,
        "quantum_advantage_claim": False,
    }


def detection_delay(
    episodes: Any,
    alerts: Any,
    *,
    episode_id: str = "episode_id",
    onset_time: str = "onset_time",
    alert_time: str = "alert_time",
    alert_episode_id: str = "episode_id",
) -> dict[str, Any]:
    """Measure episode delay only when onset and matching episode IDs exist."""
    required_episodes = {episode_id, onset_time}
    required_alerts = {alert_episode_id, alert_time}
    missing = sorted(
        (required_episodes - set(getattr(episodes, "columns", ())))
        | (required_alerts - set(getattr(alerts, "columns", ())))
    )
    if missing:
        return {
            "status": "unavailable",
            "reason": "missing episode identifiers or timestamps",
            "missing_columns": missing,
        }
    if episodes.empty:
        return {"status": "unavailable", "reason": "no episode records"}
    if episodes[episode_id].isna().any() or episodes[onset_time].isna().any():
        raise ValueError("episode IDs and onset times cannot be missing")
    if alerts[alert_episode_id].isna().any() or alerts[alert_time].isna().any():
        raise ValueError("alert episode IDs and timestamps cannot be missing")
    if episodes[episode_id].duplicated().any():
        raise ValueError("episode records must have one onset per episode ID")
    import pandas as pd

    episode_times = pd.to_datetime(episodes[onset_time], utc=True)
    alert_times = pd.to_datetime(alerts[alert_time], utc=True)
    delays: list[float | None] = []
    for (_, row), onset in zip(episodes.iterrows(), episode_times):
        matching = alert_times[
            (alerts[alert_episode_id].to_numpy() == row[episode_id])
            & (alert_times >= onset)
        ]
        delays.append(
            None if matching.empty else float((matching.min() - onset).total_seconds())
        )
    finite_delays = [delay for delay in delays if delay is not None]
    return {
        "status": "scored",
        "episodes": int(len(delays)),
        "detected_episodes": int(len(finite_delays)),
        "median_delay_seconds": (
            float(np.median(finite_delays)) if finite_delays else None
        ),
        "per_episode_delay_seconds": delays,
    }
