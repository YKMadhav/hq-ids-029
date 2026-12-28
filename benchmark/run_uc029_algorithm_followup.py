"""Bounded CTU-13 follow-up: benign adaptation, conformal alerts, and quantum arms.

Raw captures are read from the existing ignored datasets/raw/ctu13 path and
never copied. New aggregate outputs go to a new directory; existing results
are not overwritten unless --overwrite is explicitly supplied.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from benchmark.ctu13_holdout_benchmark import (
    SCENARIOS,
    chronological_cut_indices,
    load_archive_scenario,
    stratified_sample_indices,
    verify_input_manifest,
)
from benchmark.uc029_algorithm_followup import (
    FIXED_FPRS,
    MAX_KERNEL_POINTS,
    ConformalRiskController,
    SourceConditionalBenignDensity,
    cluster_bootstrap,
    detection_delay,
    fixed_fpr_metrics,
    fit_xgboost_quantum_stack,
    holm_adjust,
    minimum_calibration_size,
    paired_seed_auc_gain,
    quantum_execution_metadata,
    select_benign_shots,
    tune_quantum_kernel_controls,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "benchmark" / "results" / "uc029_algorithm_followup"
SOURCE_ID = "ctu13_mcfp_single_network"
BENIGN_PER_SOURCE_CAP = 1_000
RF_FIT_CAP = 20_000
QUANTUM_FIT_CAP = 1_000
QUANTUM_CAL_CAP = 300
QUANTUM_TEST_CAP = 500
STACK_TRAIN_CAP = 256
STACK_TEST_CAP = 500
STACK_SEEDS = 30
NUMERIC_FEATURES = 6


def _partition(data: Any) -> tuple[slice, slice, slice]:
    fit_end, calibration_end = chronological_cut_indices(data.completion_ns)
    return (
        slice(0, fit_end),
        slice(fit_end, calibration_end),
        slice(calibration_end, data.n_rows),
    )


def _sample_rows(indices: np.ndarray, limit: int, seed: int) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.int64)
    if len(indices) <= limit:
        return indices
    return np.sort(np.random.default_rng(seed).choice(indices, size=limit, replace=False))


def _scale_features(
    scaler: StandardScaler, values: np.ndarray, angle_map: bool = False
) -> np.ndarray:
    transformed = scaler.transform(values).astype(np.float64, copy=False)
    transformed = np.clip(transformed, -3.0, 3.0)
    if angle_map:
        transformed *= np.pi / 3.0
    return transformed


def _source_training_data(
    data_by_scenario: dict[int, Any], held_scenario: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    blocks_X: list[np.ndarray] = []
    blocks_y: list[np.ndarray] = []
    blocks_groups: list[np.ndarray] = []
    for scenario, data in data_by_scenario.items():
        if scenario == held_scenario:
            continue
        fit_part, _, _ = _partition(data)
        rows = np.arange(fit_part.start, fit_part.stop)
        blocks_X.append(data.numeric[rows])
        blocks_y.append(data.labels[rows])
        blocks_groups.append(np.full(len(rows), scenario, dtype=np.int16))
    return np.concatenate(blocks_X), np.concatenate(blocks_y), np.concatenate(blocks_groups)


def _summary(rows: list[dict[str, Any]], arms: tuple[str, ...]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    frame = pd.DataFrame(rows)
    for arm in arms:
        for target_fpr in FIXED_FPRS:
            scored = frame[
                frame["arm"].eq(arm)
                & frame["target_fpr"].eq(target_fpr)
                & frame["status"].eq("scored")
            ]
            row: dict[str, Any] = {
                "arm": arm,
                "target_fpr": target_fpr,
                "captures_scored": int(scored["capture"].nunique()),
                "capture_total": 13,
                "captures_unresolvable": int(
                    frame[
                        frame["arm"].eq(arm)
                        & frame["target_fpr"].eq(target_fpr)
                        & frame["status"].eq("unresolvable_calibration")
                    ]["capture"].nunique()
                ),
            }
            if len(scored):
                row["median_realized_fpr"] = float(scored["realized_fpr"].median())
                row["median_recall"] = (
                    float(scored["recall"].dropna().median())
                    if scored["recall"].notna().any()
                    else None
                )
                row["capture_bootstrap_realized_fpr"] = cluster_bootstrap(
                    scored["realized_fpr"].to_numpy(),
                    scored["capture"].to_numpy(),
                    n_resamples=2_000,
                    seed=42,
                )
                scored_recall = scored[scored["recall"].notna()]
                row["capture_bootstrap_recall"] = (
                    cluster_bootstrap(
                        scored_recall["recall"].to_numpy(),
                        scored_recall["capture"].to_numpy(),
                        n_resamples=2_000,
                        seed=42,
                    )
                    if scored_recall["capture"].nunique() > 1
                    else None
                )
            summaries.append(row)
    return summaries


def run_a_b(data_by_scenario: dict[int, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run capture-held-out A and B without fitting or tuning on target attacks."""
    rows: list[dict[str, Any]] = []
    for target_scenario, target in data_by_scenario.items():
        fit_part, cal_part, test_part = _partition(target)
        source_X, source_y, source_groups = _source_training_data(
            data_by_scenario, target_scenario
        )
        source_normal_idx = np.flatnonzero(source_y == 0)
        source_group_codes = source_groups[source_normal_idx]
        source_sample = stratified_sample_indices(
            source_group_codes,
            limit=BENIGN_PER_SOURCE_CAP * 12,
            seed=42 + target_scenario,
        )
        source_normal_X = source_X[source_normal_idx[source_sample]]
        scaler = StandardScaler().fit(source_normal_X)
        Z_source_normal = _scale_features(scaler, source_normal_X)

        target_fit_rows = np.arange(fit_part.start, fit_part.stop)
        target_fit_labels = target.labels[target_fit_rows]
        support_local = select_benign_shots(
            target_fit_labels, shot_count=20, seed=42 + target_scenario
        )
        support_rows = target_fit_rows[support_local]
        Z_support = _scale_features(scaler, target.numeric[support_rows])
        calibration_rows = np.arange(cal_part.start, cal_part.stop)
        calibration_normal_rows = calibration_rows[target.labels[calibration_rows] == 0]
        test_rows = np.arange(test_part.start, test_part.stop)
        X_test = target.numeric[test_rows]
        y_test = target.labels[test_rows]
        Z_test = _scale_features(scaler, X_test)
        Z_cal_normal = _scale_features(
            scaler, target.numeric[calibration_normal_rows]
        )

        density = SourceConditionalBenignDensity(prior_strength=20).fit(
            Z_source_normal, Z_support
        )
        a_scores = {
            "A-source-only": density.score_source(Z_cal_normal),
            "A-target-benign-conditioned": density.score_target(Z_cal_normal),
        }
        test_scores = {
            "A-source-only": density.score_source(Z_test),
            "A-target-benign-conditioned": density.score_target(Z_test),
        }
        for arm in a_scores:
            for alpha in FIXED_FPRS:
                key = {
                    "arm": arm,
                    "protocol": "leave_capture_out",
                    "source_id": SOURCE_ID,
                    "capture": target_scenario,
                    "target_fpr": alpha,
                    "benign_target_shots": 20 if arm.endswith("conditioned") else 0,
                    "calibration_normals": int(len(calibration_normal_rows)),
                }
                try:
                    metrics = fixed_fpr_metrics(
                        a_scores[arm], test_scores[arm], y_test, alpha
                    )
                    rows.append({**key, "status": "scored", **metrics})
                except ValueError as error:
                    rows.append({
                        **key,
                        "status": "unresolvable_calibration",
                        "reason": str(error),
                        "minimum_calibration_normals": minimum_calibration_size(alpha),
                    })

        # B uses source labels for fitting, target labels only to select Normal
        # calibration scores and to evaluate the final held-out test.
        rf_group_codes = source_groups * 2 + source_y
        rf_sample = stratified_sample_indices(rf_group_codes, RF_FIT_CAP, seed=42)
        rf = RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            max_samples=min(100_000, len(rf_sample)),
            n_jobs=2,
            random_state=42,
        ).fit(source_X[rf_sample], source_y[rf_sample])
        cal_scores = rf.predict_proba(target.numeric[calibration_rows])[:, 1]
        controller = ConformalRiskController(
            cal_scores[target.labels[calibration_rows] == 0]
        )
        test_score = rf.predict_proba(X_test)[:, 1]
        for alpha in FIXED_FPRS:
            metrics = controller.evaluate(test_score, y_test, alpha)
            rows.append({
                "arm": "B-random-forest-conformal",
                "protocol": "leave_capture_out",
                "source_id": SOURCE_ID,
                "capture": target_scenario,
                **metrics,
            })
    summaries = _summary(rows, (
        "A-source-only",
        "A-target-benign-conditioned",
        "B-random-forest-conformal",
    ))
    return rows, summaries


def run_c(
    data_by_scenario: dict[int, Any], target_scenario: int = 44
) -> dict[str, Any]:
    """Run a bounded exact-simulation kernel comparison on one held-out capture."""
    target = data_by_scenario[target_scenario]
    fit_part, cal_part, test_part = _partition(target)
    source_X, source_y, source_groups = _source_training_data(
        data_by_scenario, target_scenario
    )
    codes = source_groups * 2 + source_y
    selected = stratified_sample_indices(codes, QUANTUM_FIT_CAP, seed=42)
    X_pool, y_pool = source_X[selected], source_y[selected]
    fit_i, validation_i = train_test_split(
        np.arange(len(y_pool)),
        test_size=0.2,
        random_state=42,
        stratify=y_pool,
    )
    scaler = StandardScaler().fit(X_pool[fit_i])
    X_fit = _scale_features(scaler, X_pool[fit_i], angle_map=True)
    X_validation = _scale_features(scaler, X_pool[validation_i], angle_map=True)
    tuned = tune_quantum_kernel_controls(
        X_fit,
        y_pool[fit_i],
        X_validation,
        y_pool[validation_i],
        num_qubits=NUMERIC_FEATURES,
        seed=42,
        max_points=MAX_KERNEL_POINTS,
    )

    cal_rows = np.arange(cal_part.start, cal_part.stop)
    cal_normals = cal_rows[target.labels[cal_rows] == 0]
    cal_normals = _sample_rows(cal_normals, QUANTUM_CAL_CAP, seed=42)
    test_rows = np.arange(test_part.start, test_part.stop)
    test_local = stratified_sample_indices(
        target.labels[test_rows], QUANTUM_TEST_CAP, seed=43
    )
    test_rows = test_rows[test_local]
    X_cal = _scale_features(scaler, target.numeric[cal_normals], angle_map=True)
    X_test = _scale_features(scaler, target.numeric[test_rows], angle_map=True)
    y_test = target.labels[test_rows]
    evaluations: list[dict[str, Any]] = []
    for arm, result in tuned.items():
        calibration_scores = result["score"](X_cal)
        test_scores = result["score"](X_test)
        row: dict[str, Any] = {
            "arm": arm,
            "target_capture": target_scenario,
            "exact_simulation": quantum_execution_metadata("exact_simulation"),
            "num_qubits": NUMERIC_FEATURES,
            "fit_points": int(len(X_fit)),
            "validation_points": int(len(X_validation)),
            "calibration_normals": int(len(X_cal)),
            "test_points": int(len(X_test)),
            "tuning_candidates": int(result["tuning_candidates"]),
            "selected_config": result["config"],
            "validation_auc": float(result["validation_auc"]),
            "test_auc": (
                float(roc_auc_score(y_test, test_scores))
                if len(np.unique(y_test)) == 2
                else None
            ),
        }
        try:
            row.update(fixed_fpr_metrics(calibration_scores, test_scores, y_test, 0.01))
            row["test_tpr_at_1pct_calibration"] = row["recall"]
        except ValueError as error:
            row["operating_point_status"] = "unresolvable_calibration"
            row["operating_point_reason"] = str(error)
        evaluations.append(row)
    return {
        "status": "scored",
        "protocol": "leave_capture_out_single_feasibility_fold",
        "claim_status": "exploratory_exact_simulation_only",
        "test_capture": target_scenario,
        "point_cap": MAX_KERNEL_POINTS,
        "tuning_budget_per_arm": 6,
        "control_results": evaluations,
        "shot_simulation": {"status": "not_run"},
        "noisy_simulation": {"status": "not_run"},
        "hardware": {"status": "not_run"},
        "quantum_advantage_claim": False,
    }


def run_d(
    data_by_scenario: dict[int, Any], target_scenario: int = 42
) -> dict[str, Any]:
    """Run 30 paired seeds using cross-fitted quantum scores for XGBoost stacking."""
    import torch
    from src.hybrid_pipeline import HybridQNNClassifier

    target = data_by_scenario[target_scenario]
    fit_part, _, test_part = _partition(target)
    fit_rows = np.arange(fit_part.start, fit_part.stop)
    test_rows = np.arange(test_part.start, test_part.stop)
    fit_labels_all = target.labels[fit_rows]
    test_labels_all = target.labels[test_rows]
    fit_sample = stratified_sample_indices(
        fit_labels_all, STACK_TRAIN_CAP, seed=42
    )
    test_sample = stratified_sample_indices(
        test_labels_all, STACK_TEST_CAP, seed=42
    )
    X_fit = target.numeric[fit_rows][fit_sample].astype(np.float32)
    y_fit = fit_labels_all[fit_sample].astype(np.uint8)
    X_test = target.numeric[test_rows][test_sample].astype(np.float32)
    y_test = test_labels_all[test_sample].astype(np.uint8)
    baseline_scores: list[np.ndarray] = []
    stacked_scores: list[np.ndarray] = []
    seed_ids = np.arange(STACK_SEEDS)
    started = time.perf_counter()

    for seed in seed_ids:
        crossfit = StratifiedKFold(n_splits=2, shuffle=True, random_state=int(seed))
        out_of_fold = np.zeros(len(y_fit), dtype=np.float64)
        evaluation_scores: list[np.ndarray] = []
        for train_idx, hold_idx in crossfit.split(X_fit, y_fit):
            torch.manual_seed(int(seed))
            scaler = StandardScaler().fit(X_fit[train_idx])
            X_quantum_train = _scale_features(scaler, X_fit[train_idx]).astype(np.float32)
            X_quantum_holdout = _scale_features(scaler, X_fit[hold_idx]).astype(np.float32)
            X_quantum_test = _scale_features(scaler, X_test).astype(np.float32)
            model = HybridQNNClassifier(
                input_dim=X_quantum_train.shape[1],
                hidden_dim=8,
                num_qubits=4,
                num_layers=1,
                quantum_layer="vqc",
                batch_size=32,
                epochs=1,
                learning_rate=0.01,
                random_state=int(seed),
                device="cpu",
            )
            model.fit(
                X_quantum_train,
                y_fit[train_idx],
                epochs=1,
                verbose=False,
            )
            out_of_fold[hold_idx] = model.predict_proba(X_quantum_holdout)[:, 1]
            evaluation_scores.append(model.predict_proba(X_quantum_test)[:, 1])
        quantum_test_score = np.mean(evaluation_scores, axis=0)
        baseline, stacked = fit_xgboost_quantum_stack(
            X_fit,
            out_of_fold.reshape(-1, 1),
            y_fit,
            X_test,
            quantum_test_score.reshape(-1, 1),
            seed=int(seed),
            n_estimators=30,
        )
        baseline_scores.append(baseline)
        stacked_scores.append(stacked)

    paired = paired_seed_auc_gain(
        y_test,
        np.vstack(baseline_scores),
        np.vstack(stacked_scores),
        seed_ids,
        minimum_gain=0.002,
    )
    paired["holm_adjusted_p_value"] = float(holm_adjust([paired["paired_p_value"]])[0])
    paired["claim_eligible_after_holm"] = bool(
        paired["guard_passed"] and paired["holm_adjusted_p_value"] < 0.05
    )
    paired.update({
        "test_capture": target_scenario,
        "training_rows": int(len(y_fit)),
        "test_rows": int(len(y_test)),
        "crossfit_folds": 2,
        "quantum_training_epochs": 1,
        "elapsed_seconds": float(time.perf_counter() - started),
        "execution": quantum_execution_metadata("exact_simulation"),
        "claim_status": "exploratory_exact_simulation_only",
        "seed_unit_note": "30 model seeds are paired sensitivity replicates, not independent captures",
    })
    return paired


def run_followup(phase: str = "all") -> dict[str, Any]:
    if phase not in {"ab", "c", "d", "all"}:
        raise ValueError(f"unsupported phase: {phase}")
    manifest, manifest_sha256 = verify_input_manifest()
    scenarios = sorted(SCENARIOS)
    if phase == "d":
        scenarios = [42]
    data_by_scenario = {
        scenario: load_archive_scenario(scenario) for scenario in scenarios
    }
    source_holdout = {
        "status": "unavailable",
        "source_count": 1,
        "source_ids": [SOURCE_ID],
        "reason": "all 13 CTU-13 captures are from the same network/source",
        "capture_holdout_primary": "leave_capture_out over scenarios 42 through 54",
    }
    result: dict[str, Any] = {
        "phase": phase,
        "data": {
            "archive_sha256": manifest["archive"]["sha256"],
            "input_manifest_sha256": manifest_sha256,
            "staging_provenance": manifest["archive"]["staging_provenance"],
            "raw_data_stored_in_git": False,
            "license": "CC-BY 2.0; attribution and source limitations retained in data/CTU13_PROVENANCE.md",
        },
        "source_holdout": source_holdout,
        "quantum_advantage_claim": False,
    }
    if phase in {"ab", "all"}:
        a_b_rows, a_b_summary = run_a_b(data_by_scenario)
        result["a_b_rows"] = a_b_rows
        result["a_b_summary"] = a_b_summary
    if phase in {"c", "all"}:
        result["c_quantum_kernel"] = run_c(data_by_scenario)
    if phase in {"d", "all"}:
        result["d_quantum_xgboost_stack"] = run_d(data_by_scenario)
    episode = detection_delay(
        pd.DataFrame(columns=["flow_start", "flow_completion"]),
        pd.DataFrame(columns=["flow_completion"]),
        onset_time="episode_onset",
        alert_time="flow_completion",
    )
    result.update({
        "status": "completed_bounded_followup",
        "e_detection_delay": episode,
        "limits": {
            "A": "CTU-13 has one network/source, so source-held-out evidence is unavailable; capture-held-out is scored.",
            "C": "Exact statevector-equivalent Ry fidelity only; shot, noisy, and hardware results are not run.",
            "D": "One capture and 30 paired model seeds; no cross-capture inference or advantage claim.",
            "E": "Flow timestamps exist but episode IDs/onset times do not; delay is unavailable.",
        },
    })
    return result


def write_results(result: dict[str, Any], output_dir: Path, overwrite: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    phase = result["phase"]
    phase_name = {
        "ab": "a_b",
        "c": "c_quantum_kernel",
        "d": "d_quantum_stack",
        "all": "followup",
    }[phase]
    outputs: dict[Path, str] = {
        output_dir / f"{phase_name}.json": json.dumps(result, indent=2, allow_nan=False) + "\n"
    }
    if "a_b_rows" in result:
        outputs[output_dir / "a_b_fixed_fpr.csv"] = pd.DataFrame(
            result["a_b_rows"]
        ).to_csv(index=False)
        outputs[output_dir / "a_b_summary.json"] = (
            json.dumps(result["a_b_summary"], indent=2, allow_nan=False) + "\n"
        )
    for path in outputs:
        if path.exists() and not overwrite:
            raise FileExistsError(
                f"{path} already exists; choose a new output directory or pass --overwrite"
            )
    for path, content in outputs.items():
        path.write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--phase", choices=("ab", "c", "d", "all"), default="all")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    result = run_followup(phase=args.phase)
    write_results(result, args.output_dir, args.overwrite)
    print(json.dumps({
        "output_dir": str(args.output_dir),
        "phase": args.phase,
        "a_b_summary_rows": len(result.get("a_b_summary", [])),
        "c_status": result.get("c_quantum_kernel", {}).get("status"),
        "d_mean_paired_auc_gain": result.get("d_quantum_xgboost_stack", {}).get("mean_paired_auc_gain"),
        "e_detection_delay": result["e_detection_delay"]["status"],
    }, indent=2))


if __name__ == "__main__":
    main()
