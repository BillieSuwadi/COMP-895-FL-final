#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_EXECUTABLE="${PYTHON_BIN:-python}"
MODE="${1:-formal}"

if [[ $# -gt 0 ]]; then
  shift
fi

case "$MODE" in
  formal)
    NUM_CLIENTS=20
    ;;
  smoke)
    NUM_CLIENTS=5
    ;;
  *)
    echo "Usage: $0 [formal|smoke] [additional dataset arguments]" >&2
    exit 2
    ;;
esac

exec "$PYTHON_EXECUTABLE" "$REPO_ROOT/dataset/generate_cifar10.py" \
  --num-clients "$NUM_CLIENTS" \
  --partition dir \
  --alpha 0.1 \
  --seed 0 \
  --train-ratio 0.75 \
  --batch-size 16 \
  "$@"
