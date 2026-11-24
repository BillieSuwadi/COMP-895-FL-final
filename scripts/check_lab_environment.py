"""Validate the laboratory environment before downloading data or training."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-name",
        help="Optionally verify dataset/<name>/train and test partitions",
    )
    parser.add_argument(
        "--allow-cpu", action="store_true", help="Do not fail when CUDA is unavailable"
    )
    args = parser.parse_args(argv)

    required_modules = (
        "torch",
        "torchvision",
        "numpy",
        "scipy",
        "pandas",
        "sklearn",
        "h5py",
        "matplotlib",
        "seaborn",
        "calmsize",
    )
    failures: list[str] = []
    loaded = {}
    for name in required_modules:
        try:
            loaded[name] = importlib.import_module(name)
        except Exception as error:  # Report compiled-extension/import mismatches too.
            failures.append(f"{name}: {type(error).__name__}: {error}")

    if failures:
        print("Dependency import failures:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1

    torch = loaded["torch"]
    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}")
    print(f"PyTorch CUDA runtime: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA devices: {torch.cuda.device_count()}")
        for index in range(torch.cuda.device_count()):
            print(f"  [{index}] {torch.cuda.get_device_name(index)}")
    elif not args.allow_cpu:
        print("CUDA is required for the planned experiments.", file=sys.stderr)
        return 1

    if args.dataset_name:
        dataset_dir = REPOSITORY_ROOT / "dataset" / args.dataset_name
        config_path = dataset_dir / "config.json"
        train_files = sorted((dataset_dir / "train").glob("*.npz"))
        test_files = sorted((dataset_dir / "test").glob("*.npz"))
        if not config_path.is_file() or not train_files or len(train_files) != len(test_files):
            print(f"Incomplete dataset partition: {dataset_dir}", file=sys.stderr)
            return 1
        print(f"Dataset partition: {dataset_dir}")
        print(f"Client files: {len(train_files)} train / {len(test_files)} test")

    print("Laboratory environment check: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
