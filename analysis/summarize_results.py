"""Create a report-ready CSV table from one or more experiment directories."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

try:
    from .result_io import discover_runs, final_rows, validate_compatible_runs
except ImportError:  # Support direct execution from the repository root.
    from result_io import discover_runs, final_rows, validate_compatible_runs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Results root to scan recursively")
    parser.add_argument(
        "--output", type=Path, default=Path("results/summary.csv"), help="Output CSV"
    )
    parser.add_argument(
        "--allow-mixed",
        action="store_true",
        help="Allow rows from different datasets or training configurations",
    )
    args = parser.parse_args(argv)

    runs = discover_runs(args.results)
    if not args.allow_mixed:
        validate_compatible_runs(runs)
    rows = final_rows(runs)
    if not rows:
        raise SystemExit(f"No complete runs found under {args.results}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
