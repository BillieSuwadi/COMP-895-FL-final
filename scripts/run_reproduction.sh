#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_EXECUTABLE="${PYTHON_BIN:-python}"

exec "$PYTHON_EXECUTABLE" "$REPO_ROOT/scripts/run_from_config.py" \
  "$REPO_ROOT/configs/cifar10_reproduction.json" "$@"
