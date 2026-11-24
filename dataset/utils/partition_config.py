"""Configuration and cache identity for generated federated partitions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any


def _slug_number(value: float) -> str:
    rendered = format(value, ".12g")
    return rendered.replace("-", "m").replace(".", "p")


@dataclass(frozen=True)
class PartitionConfig:
    dataset: str = "Cifar10"
    num_clients: int = 20
    num_classes: int = 10
    non_iid: bool = True
    balance: bool = False
    partition: str = "dir"
    alpha: float = 0.1
    seed: int = 0
    train_ratio: float = 0.75
    batch_size: int = 16

    def __post_init__(self) -> None:
        if not self.dataset or not self.dataset.strip():
            raise ValueError("dataset must be non-empty")
        if self.num_clients <= 0:
            raise ValueError("num_clients must be positive")
        if self.num_classes <= 1:
            raise ValueError("num_classes must be greater than one")
        if self.partition not in {"dir", "pat"}:
            raise ValueError("partition must be 'dir' or 'pat'")
        if not math.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be a positive finite number")
        if not 0 < self.train_ratio < 1:
            raise ValueError("train_ratio must be between zero and one")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")

    def to_manifest(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def directory_name(self) -> str:
        balance_name = "balanced" if self.balance else "unbalanced"
        partition_name = self.partition if self.non_iid else "iid"
        return (
            f"{self.dataset}_{partition_name}_n{self.num_clients}"
            f"_a{_slug_number(self.alpha)}_s{self.seed}"
            f"_tr{_slug_number(self.train_ratio)}_{balance_name}"
        )


def build_partition_dir(base_dir: Path, config: PartitionConfig) -> Path:
    return Path(base_dir) / config.directory_name


def manifest_matches(partition_dir: Path, config: PartitionConfig) -> bool:
    manifest_path = Path(partition_dir) / "config.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    expected = config.to_manifest()
    return all(manifest.get(key) == value for key, value in expected.items())
