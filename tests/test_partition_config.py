import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


from dataset.utils.partition_config import (
    PartitionConfig,
    build_partition_dir,
    manifest_matches,
)


class PartitionConfigTests(unittest.TestCase):
    def test_identical_configs_have_identical_cache_directory(self) -> None:
        first = PartitionConfig(num_clients=20, alpha=0.1, seed=0, train_ratio=0.75)
        second = PartitionConfig(num_clients=20, alpha=0.1, seed=0, train_ratio=0.75)

        self.assertEqual(
            Path("datasets") / "Cifar10_dir_n20_a0p1_s0_tr0p75_unbalanced",
            build_partition_dir(Path("datasets"), first),
        )
        self.assertEqual(
            build_partition_dir(Path("datasets"), first),
            build_partition_dir(Path("datasets"), second),
        )

    def test_cache_directory_changes_for_partition_defining_fields(self) -> None:
        base = PartitionConfig(num_clients=20, alpha=0.1, seed=0, train_ratio=0.75)
        changed = (
            PartitionConfig(num_clients=10, alpha=0.1, seed=0, train_ratio=0.75),
            PartitionConfig(num_clients=20, alpha=0.3, seed=0, train_ratio=0.75),
            PartitionConfig(num_clients=20, alpha=0.1, seed=9, train_ratio=0.75),
            PartitionConfig(num_clients=20, alpha=0.1, seed=0, train_ratio=0.8),
        )

        base_path = build_partition_dir(Path("datasets"), base)
        self.assertTrue(all(build_partition_dir(Path("datasets"), item) != base_path for item in changed))

    def test_invalid_values_are_rejected(self) -> None:
        invalid_kwargs = (
            {"num_clients": 0},
            {"alpha": 0.0},
            {"alpha": -0.1},
            {"train_ratio": 0.0},
            {"train_ratio": 1.0},
            {"batch_size": 0},
            {"partition": "unknown"},
        )

        for kwargs in invalid_kwargs:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                PartitionConfig(**kwargs)

    def test_manifest_must_match_every_partition_field(self) -> None:
        config = PartitionConfig(num_clients=20, alpha=0.1, seed=0, train_ratio=0.75)

        with TemporaryDirectory() as directory:
            partition_dir = Path(directory)
            (partition_dir / "config.json").write_text(
                json.dumps(config.to_manifest()), encoding="utf-8"
            )
            self.assertTrue(manifest_matches(partition_dir, config))

            mismatched = config.to_manifest()
            mismatched["alpha"] = 0.3
            (partition_dir / "config.json").write_text(
                json.dumps(mismatched), encoding="utf-8"
            )
            self.assertFalse(manifest_matches(partition_dir, config))


if __name__ == "__main__":
    unittest.main()
