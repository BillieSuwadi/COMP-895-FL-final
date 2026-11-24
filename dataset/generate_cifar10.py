"""Generate deterministic federated CIFAR-10 partitions."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms

from utils.dataset_utils import check, save_file, separate_data, split_data
from utils.partition_config import PartitionConfig, build_partition_dir


DATASET_DIR = Path(__file__).resolve().parent


def generate_cifar10(config: PartitionConfig, output_dir: Path | None = None) -> Path:
    partition_dir = output_dir or build_partition_dir(DATASET_DIR, config)
    partition_dir.mkdir(parents=True, exist_ok=True)

    config_path = partition_dir / "config.json"
    train_path = partition_dir / "train"
    test_path = partition_dir / "test"
    common_check_args = dict(
        num_clients=config.num_clients,
        num_classes=config.num_classes,
        niid=config.non_iid,
        balance=config.balance,
        partition=config.partition,
        alpha_value=config.alpha,
        batch_size_value=config.batch_size,
        train_ratio=config.train_ratio,
        seed=config.seed,
    )
    if check(
        str(config_path),
        str(train_path) + os.sep,
        str(test_path) + os.sep,
        **common_check_args,
    ):
        return partition_dir

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    raw_root = DATASET_DIR / "_raw" / "Cifar10"
    trainset = torchvision.datasets.CIFAR10(
        root=str(raw_root), train=True, download=True, transform=transform
    )
    testset = torchvision.datasets.CIFAR10(
        root=str(raw_root), train=False, download=True, transform=transform
    )
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=len(trainset.data), shuffle=False
    )
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=len(testset.data), shuffle=False
    )
    for _, train_data in enumerate(trainloader, 0):
        trainset.data, trainset.targets = train_data
    for _, test_data in enumerate(testloader, 0):
        testset.data, testset.targets = test_data

    dataset_image = np.concatenate(
        (
            trainset.data.cpu().detach().numpy(),
            testset.data.cpu().detach().numpy(),
        )
    )
    dataset_label = np.concatenate(
        (
            trainset.targets.cpu().detach().numpy(),
            testset.targets.cpu().detach().numpy(),
        )
    )

    x_by_client, y_by_client, statistics = separate_data(
        (dataset_image, dataset_label),
        config.num_clients,
        config.num_classes,
        config.non_iid,
        config.balance,
        config.partition,
        alpha_value=config.alpha,
        batch_size_value=config.batch_size,
        train_ratio=config.train_ratio,
        seed=config.seed,
    )
    train_data, test_data = split_data(
        x_by_client, y_by_client, train_ratio=config.train_ratio, seed=config.seed
    )
    save_file(
        str(config_path),
        str(train_path) + os.sep,
        str(test_path) + os.sep,
        train_data,
        test_data,
        config.num_clients,
        config.num_classes,
        statistics,
        config.non_iid,
        config.balance,
        config.partition,
        alpha_value=config.alpha,
        batch_size_value=config.batch_size,
        train_ratio=config.train_ratio,
        seed=config.seed,
        extra_config=config.to_manifest(),
    )
    return partition_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-clients", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-ratio", type=float, default=0.75)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--partition", choices=("dir", "pat"), default="dir")
    parser.add_argument("--balance", action="store_true")
    parser.add_argument("--iid", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    return parser


def _legacy_config(arguments: list[str]) -> tuple[PartitionConfig, Path] | None:
    if len(arguments) != 3 or arguments[0] not in {"iid", "noniid"}:
        return None
    partition = arguments[2] if arguments[2] != "-" else "pat"
    return (
        PartitionConfig(
            non_iid=arguments[0] == "noniid",
            balance=arguments[1] == "balance",
            partition=partition,
            alpha=0.1,
            seed=1,
            train_ratio=0.75,
            batch_size=10,
        ),
        DATASET_DIR / "Cifar10",
    )


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    legacy = _legacy_config(arguments)
    if legacy is not None:
        config, output_dir = legacy
        print("Warning: using legacy CIFAR-10 generator arguments.", file=sys.stderr)
    else:
        args = build_parser().parse_args(arguments)
        config = PartitionConfig(
            num_clients=args.num_clients,
            non_iid=not args.iid,
            balance=args.balance,
            partition=args.partition,
            alpha=args.alpha,
            seed=args.seed,
            train_ratio=args.train_ratio,
            batch_size=args.batch_size,
        )
        output_dir = args.output_dir

    generated_dir = generate_cifar10(config, output_dir)
    print(f"DATASET_NAME={generated_dir.name}")
    print(f"DATASET_PATH={generated_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
