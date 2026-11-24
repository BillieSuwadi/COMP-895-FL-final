"""Collision-safe structured logging for federated experiments."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Iterable, Mapping, Any


ROUND_FIELDS = (
    "round",
    "weighted_test_accuracy",
    "macro_test_accuracy",
    "std_test_accuracy",
    "weighted_train_loss",
    "test_auc",
    "elapsed_seconds",
    "selected_client_ids",
)
CLIENT_FIELDS = (
    "round",
    "client_id",
    "test_samples",
    "correct",
    "accuracy",
)
AGGREGATION_FIELDS = (
    "round",
    "client_id",
    "fim",
    "participation_gap",
    "adjusted_score",
    "aggregation_weight",
    "pg_lambda",
    "fallback_reason",
)


def _git_metadata(repository_root: Path) -> dict[str, Any]:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status_lines = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repository_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        ignored_artifact_prefixes = (
            "results/",
            "dataset/_raw/",
            "dataset/Cifar10_",
            "dataset/Cifar100_",
            "models/",
            "items/",
        )
        changed_paths = []
        for line in status_lines:
            path = line[3:].split(" -> ")[-1]
            if not path.startswith(ignored_artifact_prefixes):
                changed_paths.append(path)
        return {
            "git_sha": sha,
            "git_dirty": bool(status_lines),
            "git_code_dirty": bool(changed_paths),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"git_sha": None, "git_dirty": None, "git_code_dirty": None}


def _runtime_metadata() -> dict[str, Any]:
    metadata = {
        "pytorch_version": None,
        "pytorch_cuda_runtime": None,
        "cuda_available": None,
        "cuda_device_names": [],
    }
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        metadata.update(
            {
                "pytorch_version": str(torch.__version__),
                "pytorch_cuda_runtime": torch.version.cuda,
                "cuda_available": cuda_available,
                "cuda_device_names": [
                    torch.cuda.get_device_name(index)
                    for index in range(torch.cuda.device_count())
                ]
                if cuda_available
                else [],
            }
        )
    except (ImportError, RuntimeError):
        pass
    return metadata


def _partition_metadata(
    repository_root: Path, config: Mapping[str, Any]
) -> dict[str, Any]:
    dataset_name = config.get("dataset")
    if not isinstance(dataset_name, str) or not dataset_name:
        return {"partition_manifest_path": None, "partition_manifest": None}
    manifest_path = repository_root / "dataset" / dataset_name / "config.json"
    if not manifest_path.is_file():
        return {"partition_manifest_path": None, "partition_manifest": None}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {
            "partition_manifest_path": str(manifest_path.relative_to(repository_root)),
            "partition_manifest": None,
            "partition_manifest_error": "unreadable or invalid JSON",
        }
    return {
        "partition_manifest_path": str(manifest_path.relative_to(repository_root)),
        "partition_manifest": manifest,
    }


class ExperimentLogger:
    def __init__(
        self, output_root: Path, run_id: str, config: Mapping[str, Any]
    ) -> None:
        self.output_root = Path(output_root).expanduser().resolve()
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.run_dir = self._create_unique_run_dir(run_id)

        repository_root = Path(__file__).resolve().parents[2]
        recorded_config = dict(config)
        recorded_config.update(_git_metadata(repository_root))
        recorded_config.update(_runtime_metadata())
        recorded_config.update(_partition_metadata(repository_root, config))
        recorded_config.update(
            {
                "python_version": platform.python_version(),
                "platform": platform.platform(),
                "executable": sys.executable,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "resolved_run_directory": self.run_dir.name,
            }
        )
        self._write_json("config.json", recorded_config)

    def _create_unique_run_dir(self, run_id: str) -> Path:
        candidate = self.output_root / run_id
        attempt = 1
        while True:
            try:
                candidate.mkdir()
                return candidate
            except FileExistsError:
                attempt += 1
                candidate = self.output_root / f"{run_id}-r{attempt:02d}"

    def _write_json(self, filename: str, payload: Mapping[str, Any]) -> None:
        destination = self.run_dir / filename
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        temporary.replace(destination)

    def artifact_path(self, filename: str) -> Path:
        """Return a safe path for a run-scoped model or compatibility artifact."""
        candidate = Path(filename)
        if candidate.name != filename or candidate.is_absolute():
            raise ValueError("artifact filename must be a single relative path component")
        return self.run_dir / filename

    def _append_csv(
        self, filename: str, fieldnames: tuple[str, ...], records: Iterable[Mapping[str, Any]]
    ) -> None:
        destination = self.run_dir / filename
        write_header = not destination.exists()
        with destination.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            for record in records:
                row = {field: record.get(field, "") for field in fieldnames}
                if isinstance(row.get("selected_client_ids"), (list, tuple)):
                    row["selected_client_ids"] = json.dumps(row["selected_client_ids"])
                writer.writerow(row)

    def log_round(self, record: Mapping[str, Any]) -> None:
        self._append_csv("round_metrics.csv", ROUND_FIELDS, [record])

    def log_clients(self, records: Iterable[Mapping[str, Any]]) -> None:
        self._append_csv("client_metrics.csv", CLIENT_FIELDS, records)

    def log_aggregation(self, records: Iterable[Mapping[str, Any]]) -> None:
        self._append_csv("aggregation_weights.csv", AGGREGATION_FIELDS, records)

    def write_summary(self, summary: Mapping[str, Any]) -> None:
        self._write_json("summary.json", summary)

    def log_message(self, message: str) -> None:
        with (self.run_dir / "run.log").open("a", encoding="utf-8") as handle:
            handle.write(message.rstrip() + "\n")
