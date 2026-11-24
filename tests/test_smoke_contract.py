import json
from pathlib import Path
import unittest

from dataset.utils.partition_config import PartitionConfig
from scripts.run_from_config import expand_runs, load_manifest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


class SmokeContractTests(unittest.TestCase):
    def test_dataset_names_match_deterministic_partition_slugs(self):
        expected = {
            "configs/cifar10_smoke.json": PartitionConfig(num_clients=5).directory_name,
            "configs/cifar10_reproduction.json": PartitionConfig(num_clients=20).directory_name,
            "configs/cifar10_ablation.json": PartitionConfig(num_clients=20).directory_name,
            "configs/cifar10_pg.json": PartitionConfig(num_clients=20).directory_name,
        }
        for relative_path, dataset_name in expected.items():
            manifest = json.loads(
                (REPOSITORY_ROOT / relative_path).read_text(encoding="utf-8")
            )
            self.assertEqual(dataset_name, manifest["common"]["dataset"])

    def test_smoke_manifest_is_small_but_covers_all_primary_algorithms(self):
        commands = expand_runs(
            load_manifest(REPOSITORY_ROOT / "configs/cifar10_smoke.json")
        )
        rendered = [" ".join(command) for command in commands]
        self.assertEqual(3, len(commands))
        self.assertTrue(all("--global_rounds 2" in command for command in rendered))
        self.assertTrue(all("--local_epochs 1" in command for command in rendered))
        self.assertTrue(any("--algorithm FedPer" in command for command in rendered))
        self.assertTrue(any("--fedas-variant official" in command for command in rendered))
        self.assertTrue(any("--fedas-variant pg" in command for command in rendered))

    def test_all_documented_shell_launchers_exist(self):
        names = (
            "generate_cifar10.sh",
            "run_smoke.sh",
            "run_reproduction.sh",
            "run_ablation.sh",
            "run_pg.sh",
        )
        for name in names:
            path = REPOSITORY_ROOT / "scripts" / name
            self.assertTrue(path.is_file(), path)
            self.assertIn("set -euo pipefail", path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
