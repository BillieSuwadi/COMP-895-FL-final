"""Plot accuracy curves and final-accuracy comparisons for FedAS runs."""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from .result_io import discover_runs, final_rows, validate_compatible_runs
except ImportError:  # Support direct execution from the repository root.
    from result_io import discover_runs, final_rows, validate_compatible_runs


def _label(run) -> str:
    algorithm = str(run.config.get("algorithm", ""))
    variant = str(run.config.get("fedas_variant", ""))
    if algorithm == "FedAS" and variant:
        return f"FedAS-{variant}"
    return algorithm or run.name


def _context(runs) -> str:
    first = runs[0]
    manifest = first.config.get("partition_manifest") or {}
    alpha = manifest.get("alpha", "unknown") if isinstance(manifest, dict) else "unknown"
    ratios = sorted({str(run.config.get("join_ratio", "?")) for run in runs})
    seeds = sorted({str(run.config.get("seed", "?")) for run in runs})
    return (
        f"{first.config.get('dataset', 'dataset')}; alpha={alpha}; "
        f"P={','.join(ratios)}; seed={','.join(seeds)}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Results root to scan recursively")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/figures")
    )
    parser.add_argument("--format", choices=("png", "pdf", "svg"), default="png")
    args = parser.parse_args(argv)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise SystemExit("matplotlib is required to generate figures") from error

    runs = discover_runs(args.results)
    validate_compatible_runs(runs)
    rows = final_rows(runs)
    if not runs or not rows:
        raise SystemExit(f"No complete runs found under {args.results}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    fig, axis = plt.subplots(figsize=(8, 5))
    for run in runs:
        axis.plot(
            [row["round"] for row in run.rounds],
            [row["weighted_test_accuracy"] for row in run.rounds],
            marker="o",
            markersize=3,
            linewidth=1.5,
            label=f"{_label(run)} ({run.name})",
        )
    axis.set_xlabel("Global round")
    axis.set_ylabel("Weighted personalized test accuracy")
    axis.set_title(f"Personalized accuracy by communication round\n{_context(runs)}")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    fig.tight_layout()
    curve_path = args.output_dir / f"accuracy_vs_round.{args.format}"
    fig.savefig(curve_path, dpi=200)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(max(7, len(rows) * 1.1), 5))
    labels = [row["run_name"] for row in rows]
    values = [row["final_weighted_test_accuracy"] for row in rows]
    axis.bar(labels, values, color="#2878B5")
    axis.set_ylabel("Final weighted personalized test accuracy")
    axis.set_title(f"Final accuracy comparison\n{_context(runs)}")
    axis.tick_params(axis="x", rotation=35)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    final_path = args.output_dir / f"final_accuracy.{args.format}"
    fig.savefig(final_path, dpi=200)
    plt.close(fig)

    print(f"Wrote {curve_path}")
    print(f"Wrote {final_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
