"""Load the structured output written by ``ExperimentLogger``."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable


INTEGER_FIELDS = {"round", "client_id", "test_samples", "correct", "participation_gap"}
FLOAT_FIELDS = {
    "weighted_test_accuracy",
    "macro_test_accuracy",
    "std_test_accuracy",
    "weighted_train_loss",
    "test_auc",
    "elapsed_seconds",
    "accuracy",
    "fim",
    "adjusted_score",
    "aggregation_weight",
    "pg_lambda",
}
COMPARISON_FIELDS = (
    "dataset",
    "partition_manifest",
    "num_clients",
    "num_classes",
    "model",
    "batch_size",
    "local_epochs",
    "global_rounds",
)


@dataclass(frozen=True)
class RunResult:
    path: Path
    config: dict[str, Any]
    rounds: list[dict[str, Any]]
    summary: dict[str, Any]

    @property
    def name(self) -> str:
        return str(self.config.get("run_name") or self.path.name)


def _load_json(path: Path, *, required: bool = True) -> dict[str, Any]:
    if not path.exists() and not required:
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Unable to load JSON file {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _convert(field: str, value: str) -> Any:
    if value == "":
        return None
    if field in INTEGER_FIELDS:
        return int(float(value))
    if field in FLOAT_FIELDS:
        return float(value)
    if field == "selected_client_ids":
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def load_csv(path: Path) -> list[dict[str, Any]]:
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            return [
                {field: _convert(field, value) for field, value in row.items()}
                for row in csv.DictReader(handle)
            ]
    except OSError as error:
        raise ValueError(f"Unable to load CSV file {path}: {error}") from error


def load_run(path: Path) -> RunResult:
    run_dir = Path(path)
    config = _load_json(run_dir / "config.json")
    rounds = load_csv(run_dir / "round_metrics.csv")
    if not rounds:
        raise ValueError(f"Run has no round metrics: {run_dir}")
    required_columns = {"round", "weighted_test_accuracy"}
    missing_columns = required_columns - set(rounds[0])
    if missing_columns:
        raise ValueError(
            f"Run {run_dir} is missing metric columns: {sorted(missing_columns)}"
        )
    actual_rounds = [row["round"] for row in rounds]
    if actual_rounds != sorted(set(actual_rounds)):
        raise ValueError(f"Run {run_dir} has duplicate or unsorted rounds: {actual_rounds}")
    global_rounds = config.get("global_rounds")
    eval_gap = config.get("eval_gap")
    if isinstance(global_rounds, int) and isinstance(eval_gap, int) and eval_gap > 0:
        expected_rounds = list(range(0, global_rounds + 1, eval_gap))
        if actual_rounds != expected_rounds:
            raise ValueError(
                f"Run {run_dir} has missing or unexpected rounds; "
                f"expected {expected_rounds}, got {actual_rounds}"
            )
    summary = _load_json(run_dir / "summary.json", required=False)
    return RunResult(run_dir, config, rounds, summary)


def discover_runs(root: Path) -> list[RunResult]:
    result_root = Path(root)
    if not result_root.exists():
        raise ValueError(f"Results directory does not exist: {result_root}")
    runs: list[RunResult] = []
    for config_path in sorted(result_root.rglob("config.json")):
        run_dir = config_path.parent
        if not (run_dir / "round_metrics.csv").is_file():
            continue
        runs.append(load_run(run_dir))
    return sorted(runs, key=lambda run: run.name)


def _comparable_value(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def validate_compatible_runs(
    runs: Iterable[RunResult], fields: Iterable[str] = COMPARISON_FIELDS
) -> None:
    run_list = list(runs)
    for field in fields:
        observed: dict[str, list[str]] = {}
        for run in run_list:
            value = run.config.get(field)
            if value is None or value == "":
                continue
            observed.setdefault(_comparable_value(value), []).append(run.name)
        if len(observed) > 1:
            detail = "; ".join(
                f"{value}: {names}" for value, names in observed.items()
            )
            raise ValueError(
                f"Cannot compare runs with different {field} values ({detail})"
            )


def final_rows(runs: Iterable[RunResult]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run in sorted(runs, key=lambda item: item.name):
        final_round = run.rounds[-1]
        weighted_values = [
            row["weighted_test_accuracy"]
            for row in run.rounds
            if row.get("weighted_test_accuracy") is not None
        ]
        if not weighted_values:
            continue
        rows.append(
            {
                "run_name": run.name,
                "algorithm": run.config.get("algorithm", ""),
                "fedas_variant": run.config.get("fedas_variant", ""),
                "join_ratio": run.config.get("join_ratio", ""),
                "pg_lambda": run.config.get("pg_lambda", ""),
                "seed": run.config.get("seed", ""),
                "final_round": final_round.get("round", ""),
                "final_weighted_test_accuracy": run.summary.get(
                    "final_weighted_test_accuracy", weighted_values[-1]
                ),
                "best_weighted_test_accuracy": run.summary.get(
                    "best_weighted_test_accuracy", max(weighted_values)
                ),
                "final_macro_test_accuracy": final_round.get(
                    "macro_test_accuracy", ""
                ),
                "final_std_test_accuracy": final_round.get(
                    "std_test_accuracy", ""
                ),
            }
        )
    return rows
