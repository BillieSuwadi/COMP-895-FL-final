#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_EXECUTABLE="${PYTHON_BIN:-python}"

cd "$REPO_ROOT"

echo "[1/4] Compiling Python sources"
"$PYTHON_EXECUTABLE" -m compileall -q analysis dataset system scripts tests

echo "[2/4] Running unit and contract tests"
"$PYTHON_EXECUTABLE" -m unittest discover -s tests -v

echo "[3/4] Checking shell syntax"
for script in scripts/*.sh; do
  bash -n "$script"
done

echo "[4/4] Expanding experiment manifests"
"$PYTHON_EXECUTABLE" scripts/run_from_config.py configs/cifar10_smoke.json --dry-run >/dev/null
"$PYTHON_EXECUTABLE" scripts/run_from_config.py configs/cifar10_reproduction.json --dry-run >/dev/null
"$PYTHON_EXECUTABLE" scripts/run_from_config.py configs/cifar10_ablation.json --dry-run >/dev/null
"$PYTHON_EXECUTABLE" scripts/run_from_config.py configs/cifar10_pg.json --dry-run >/dev/null

echo "Project checks: OK"
