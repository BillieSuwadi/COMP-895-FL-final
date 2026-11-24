from pathlib import Path
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
PINNED_COMMIT = "1a4f5fdb0111a11e92559f6caaa1392e4c181ac1"


class UpstreamLayoutTests(unittest.TestCase):
    def test_required_upstream_entry_points_are_present(self) -> None:
        required_paths = (
            "system/main.py",
            "system/flcore/clients/clientas.py",
            "system/flcore/servers/serveras.py",
            "system/flcore/servers/serverper.py",
            "dataset/generate_cifar10.py",
            "dataset/utils/dataset_utils.py",
        )

        missing = [
            relative_path
            for relative_path in required_paths
            if not (REPOSITORY_ROOT / relative_path).is_file()
        ]

        self.assertEqual([], missing, f"Missing pinned upstream files: {missing}")

    def test_upstream_provenance_records_pinned_commit(self) -> None:
        provenance_path = REPOSITORY_ROOT / "UPSTREAM.md"

        self.assertTrue(provenance_path.is_file(), "UPSTREAM.md must exist")
        self.assertIn(PINNED_COMMIT, provenance_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
