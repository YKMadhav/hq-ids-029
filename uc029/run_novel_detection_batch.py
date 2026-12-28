"""Resumable, bounded multi-seed orchestration for the CTU-13 follow-up."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

import numpy
import pandas
import sklearn

from benchmark.ctu13_multi_scenario_benchmark import SCENARIOS
from uc029.run_novel_detection import (
    FAMILY_FOR_SCENARIO,
    RESULTS_DIR,
)
from uc029.novel_detection import TARGET_FPRS


DETECTORS = (
    "benign_transition_1nn",
    "source_residual_transition_1nn",
    "family_residual_transition_1nn",
    "benign_group_edge",
)
METHODS = ("fixed_fpr_order_statistic", "split_conformal")
PROTOCOL_NAMES = {
    "future_time": "future_time_within_capture",
    "leave_capture": "leave_capture_then_future_time",
    "leave_family": "leave_family_then_future_time",
}
LEDGER_FIELDS = (
    "started_utc", "protocol", "scenario", "family", "seed", "status",
    "wall_seconds", "flow_detector_test_units", "edge_window_test_units",
    "total_detector_test_units", "end_to_end_units_per_second",
    "python", "platform", "machine", "processor", "logical_cpu_count",
    "numpy", "pandas", "scikit_learn",
)


def expected_chunk_keys(protocol: str, scenario: int, seed: int) -> set[tuple]:
    protocol_name = PROTOCOL_NAMES[protocol]
    return {
        (protocol_name, scenario, seed, detector, method, float(target_fpr))
        for detector in DETECTORS
        for method in METHODS
        for target_fpr in TARGET_FPRS
    }


def chunk_state(
    result_path: Path, protocol: str, scenario: int, seed: int
) -> str:
    if not result_path.exists():
        return "pending"
    results = pandas.read_csv(result_path)
    if "seed" not in results:
        results["seed"] = 42
    protocol_name = PROTOCOL_NAMES[protocol]
    matching = results.loc[
        results["protocol"].eq(protocol_name)
        & pandas.to_numeric(results["scenario"], errors="coerce").eq(scenario)
        & pandas.to_numeric(results["seed"], errors="coerce").eq(seed)
    ]
    expected = expected_chunk_keys(protocol, scenario, seed)
    rows_by_key: dict[tuple, list[str]] = {}
    for row in matching.itertuples():
        if (
            pandas.isna(row.scenario)
            or pandas.isna(row.detector)
            or pandas.isna(row.threshold_method)
            or pandas.isna(row.target_fpr)
        ):
            continue
        key = (
            row.protocol,
            int(row.scenario),
            int(row.seed),
            row.detector,
            row.threshold_method,
            float(row.target_fpr),
        )
        rows_by_key.setdefault(key, []).append(row.status)
    keys = set(rows_by_key)
    if (
        keys == expected
        and all(statuses == ["scored"] for statuses in rows_by_key.values())
    ):
        return "complete"
    if keys:
        return "partial"
    return "pending"


def _atomic_write_ledger(path: Path, records: list[dict[str, object]]) -> None:
    old_records: list[dict[str, str]] = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as stream:
            old_records = list(csv.DictReader(stream))
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=LEDGER_FIELDS, lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(old_records)
            writer.writerows(records)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _runtime_context() -> dict[str, object]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "not reported",
        "logical_cpu_count": os.cpu_count(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scikit_learn": sklearn.__version__,
    }


def _score_units(result_path: Path, protocol: str, scenario: int, seed: int) -> tuple[int, int]:
    results = pandas.read_csv(result_path)
    matching = results.loc[
        results["protocol"].eq(PROTOCOL_NAMES[protocol])
        & pandas.to_numeric(results["scenario"], errors="coerce").eq(scenario)
        & pandas.to_numeric(results["seed"], errors="coerce").eq(seed)
        & results["status"].eq("scored")
    ].drop_duplicates(["detector"])
    flow_rows = matching.loc[matching["detector"].ne("benign_group_edge")]
    edge_rows = matching.loc[matching["detector"].eq("benign_group_edge")]

    def units(frame: pandas.DataFrame) -> int:
        columns = ["n_test_normal", "n_test_attack"]
        values = frame.reindex(columns=columns).apply(
            pandas.to_numeric, errors="coerce"
        ).fillna(0)
        return int(values.to_numpy().sum())

    return units(flow_rows), units(edge_rows)


def run_batch(
    *,
    seeds: list[int],
    scenarios: list[int],
    protocols: list[str],
    output_dir: Path,
    max_jobs: int | None,
    timeout_seconds: int,
) -> list[dict[str, object]]:
    result_path = output_dir / "per_scenario.csv"
    ledger_path = output_dir / "runtime_pilot.csv"
    records: list[dict[str, object]] = []
    jobs = [
        (protocol, scenario, seed)
        for seed in seeds
        for protocol in protocols
        for scenario in scenarios
    ]
    launched = 0
    for protocol, scenario, seed in jobs:
        state = chunk_state(result_path, protocol, scenario, seed)
        if state == "complete":
            continue
        if state == "partial":
            raise RuntimeError(
                f"result chunk is partially present; refusing to overwrite: "
                f"{protocol}/{scenario}/seed={seed}"
            )
        if max_jobs is not None and launched >= max_jobs:
            break

        started = datetime.now(timezone.utc).isoformat()
        command = [
            sys.executable, "-m", "uc029.run_novel_detection",
            "--protocols", protocol,
            "--scenarios", str(scenario),
            "--seed", str(seed),
            "--output-dir", str(output_dir),
            "--merge",
        ]
        before = time.perf_counter()
        try:
            subprocess.run(command, check=True, timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            _atomic_write_ledger(ledger_path, [{
                "started_utc": started,
                "protocol": protocol,
                "scenario": scenario,
                "family": FAMILY_FOR_SCENARIO[scenario],
                "seed": seed,
                "status": "timeout",
                "wall_seconds": time.perf_counter() - before,
                **_runtime_context(),
            }])
            raise
        except subprocess.CalledProcessError:
            _atomic_write_ledger(ledger_path, [{
                "started_utc": started,
                "protocol": protocol,
                "scenario": scenario,
                "family": FAMILY_FOR_SCENARIO[scenario],
                "seed": seed,
                "status": "failed",
                "wall_seconds": time.perf_counter() - before,
                **_runtime_context(),
            }])
            raise
        elapsed = time.perf_counter() - before
        if chunk_state(result_path, protocol, scenario, seed) != "complete":
            raise RuntimeError(
                f"runner did not write a complete scored chunk: "
                f"{protocol}/{scenario}/seed={seed}"
            )
        flow_units, edge_units = _score_units(
            result_path, protocol, scenario, seed
        )
        units = flow_units + edge_units
        record = {
            "started_utc": started,
            "protocol": protocol,
            "scenario": scenario,
            "family": FAMILY_FOR_SCENARIO[scenario],
            "seed": seed,
            "status": "completed",
            "wall_seconds": elapsed,
            "flow_detector_test_units": flow_units,
            "edge_window_test_units": edge_units,
            "total_detector_test_units": units,
            "end_to_end_units_per_second": units / elapsed if elapsed else None,
            **_runtime_context(),
        }
        records.append(record)
        _atomic_write_ledger(ledger_path, [record])
        launched += 1
        print(
            f"completed {protocol} scenario={scenario} seed={seed}: "
            f"{elapsed:.1f}s, {units} detector test units",
            flush=True,
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", required=True, type=int)
    parser.add_argument("--scenarios", nargs="+", type=int, default=list(SCENARIOS))
    parser.add_argument(
        "--protocols", nargs="+", choices=tuple(PROTOCOL_NAMES),
        default=("future_time",),
    )
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--max-jobs", type=int)
    parser.add_argument("--timeout-seconds", type=int, default=300)
    args = parser.parse_args()
    if any(scenario not in SCENARIOS for scenario in args.scenarios):
        parser.error("scenarios must be CTU-13 scenarios 42 through 54")
    if args.max_jobs is not None and args.max_jobs < 1:
        parser.error("--max-jobs must be positive")
    if args.timeout_seconds < 1:
        parser.error("--timeout-seconds must be positive")
    records = run_batch(
        seeds=args.seeds,
        scenarios=args.scenarios,
        protocols=args.protocols,
        output_dir=args.output_dir,
        max_jobs=args.max_jobs,
        timeout_seconds=args.timeout_seconds,
    )
    print(f"Completed {len(records)} new chunks; results in {args.output_dir}")


if __name__ == "__main__":
    main()
