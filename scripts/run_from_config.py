"""Expand and execute explicit FedAS experiment manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Any, Mapping


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SYSTEM_DIR = REPOSITORY_ROOT / "system"

OPTION_NAMES = {
    "algorithm": "--algorithm",
    "auto_break": "--auto_break",
    "batch_size": "--batch_size",
    "client_drop_rate": "--client_drop_rate",
    "dataset": "--dataset",
    "deterministic": "--deterministic",
    "device": "--device",
    "device_id": "--device_id",
    "eval_gap": "--eval_gap",
    "fedas_variant": "--fedas-variant",
    "global_rounds": "--global_rounds",
    "join_ratio": "--join_ratio",
    "learning_rate_decay": "--learning_rate_decay",
    "local_epochs": "--local_epochs",
    "local_learning_rate": "--local_learning_rate",
    "model": "--model",
    "num_classes": "--num_classes",
    "num_clients": "--num_clients",
    "output_dir": "--output-dir",
    "pg_lambda": "--pg-lambda",
    "random_join_ratio": "--random_join_ratio",
    "run_name": "--run-name",
    "seed": "--seed",
    "times": "--times",
}


def load_manifest(path: Path) -> dict[str, Any]:
    try:
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Unable to load manifest {path}: {error}") from error
    if not isinstance(manifest, dict):
        raise ValueError("Manifest root must be an object")
    return manifest


def _stringify(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def expand_runs(manifest: Mapping[str, Any]) -> list[list[str]]:
    common = manifest.get("common", {})
    runs = manifest.get("runs")
    if not isinstance(common, dict) or not isinstance(runs, list) or not runs:
        raise ValueError("Manifest requires an object 'common' and a non-empty list 'runs'")

    expanded: list[list[str]] = []
    seen_names: set[str] = set()
    for run in runs:
        if not isinstance(run, dict) or not isinstance(run.get("args", {}), dict):
            raise ValueError("Each run must be an object with an args object")
        name = run.get("name")
        if not isinstance(name, str) or not name.strip() or name in seen_names:
            raise ValueError("Every run needs a unique non-empty name")
        seen_names.add(name)
        resolved = dict(common)
        resolved.update(run.get("args", {}))
        resolved.setdefault("run_name", name)

        unknown = sorted(set(resolved) - set(OPTION_NAMES))
        if unknown:
            raise ValueError(f"Unknown manifest arguments: {unknown}")
        if "algorithm" not in resolved or "dataset" not in resolved:
            raise ValueError(f"Run {name!r} must define algorithm and dataset")

        command = ["main.py"]
        for key in sorted(resolved):
            command.extend((OPTION_NAMES[key], _stringify(resolved[key])))
        expanded.append(command)
    return expanded


def _run_name(command: list[str]) -> str:
    return command[command.index("--run-name") + 1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only")
    args = parser.parse_args(argv)

    commands = expand_runs(load_manifest(args.manifest))
    if args.only:
        commands = [command for command in commands if _run_name(command) == args.only]
        if not commands:
            raise SystemExit(f"No run named {args.only!r} in {args.manifest}")

    for command in commands:
        full_command = [sys.executable, *command]
        if args.dry_run:
            print(shlex.join(full_command))
        else:
            print(f"\n=== Running {_run_name(command)} ===", flush=True)
            subprocess.run(full_command, cwd=SYSTEM_DIR, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

