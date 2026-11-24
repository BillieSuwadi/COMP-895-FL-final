import csv
import json
from pathlib import Path
import tempfile
import unittest

from analysis.result_io import (
    discover_runs,
    final_rows,
    load_run,
    validate_compatible_runs,
)


class ResultAnalysisTests(unittest.TestCase):
    def _write_run(
        self,
        root: Path,
        name: str,
        *,
        algorithm: str,
        variant: str,
        accuracies: list[float],
    ) -> Path:
        run_dir = root / name
        run_dir.mkdir()
        (run_dir / "config.json").write_text(
            json.dumps(
                {
                    "run_name": name,
                    "algorithm": algorithm,
                    "fedas_variant": variant,
                    "join_ratio": 0.6,
                    "pg_lambda": 0.5,
                    "seed": 0,
                }
            ),
            encoding="utf-8",
        )
        with (run_dir / "round_metrics.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=("round", "weighted_test_accuracy", "macro_test_accuracy"),
            )
            writer.writeheader()
            for round_number, accuracy in enumerate(accuracies):
                writer.writerow(
                    {
                        "round": round_number,
                        "weighted_test_accuracy": accuracy,
                        "macro_test_accuracy": accuracy - 0.01,
                    }
                )
        (run_dir / "summary.json").write_text(
            json.dumps(
                {
                    "final_weighted_test_accuracy": accuracies[-1],
                    "best_weighted_test_accuracy": max(accuracies),
                }
            ),
            encoding="utf-8",
        )
        return run_dir

    def test_load_run_parses_configuration_and_numeric_round_metrics(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = self._write_run(
                Path(temporary),
                "official-seed0",
                algorithm="FedAS",
                variant="official",
                accuracies=[0.25, 0.5],
            )
            run = load_run(run_dir)

        self.assertEqual("official-seed0", run.name)
        self.assertEqual("FedAS", run.config["algorithm"])
        self.assertEqual([0, 1], [row["round"] for row in run.rounds])
        self.assertEqual([0.25, 0.5], [row["weighted_test_accuracy"] for row in run.rounds])

    def test_discover_runs_ignores_incomplete_directories(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            expected = self._write_run(
                root,
                "complete",
                algorithm="FedPer",
                variant="official",
                accuracies=[0.4],
            )
            (root / "incomplete").mkdir()
            (root / "incomplete" / "config.json").write_text("{}", encoding="utf-8")

            runs = discover_runs(root)

        self.assertEqual([expected.name], [run.name for run in runs])

    def test_final_rows_are_report_ready_and_sorted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_run(
                root,
                "z-pg",
                algorithm="FedAS",
                variant="pg",
                accuracies=[0.3, 0.6],
            )
            self._write_run(
                root,
                "a-fedper",
                algorithm="FedPer",
                variant="official",
                accuracies=[0.2, 0.4],
            )

            rows = final_rows(discover_runs(root))

        self.assertEqual(["a-fedper", "z-pg"], [row["run_name"] for row in rows])
        self.assertEqual(0.4, rows[0]["final_weighted_test_accuracy"])
        self.assertEqual(0.6, rows[1]["best_weighted_test_accuracy"])

    def test_missing_evaluation_round_is_reported(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = self._write_run(
                Path(temporary),
                "missing-round",
                algorithm="FedAS",
                variant="official",
                accuracies=[0.2, 0.3],
            )
            config_path = run_dir / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config.update({"global_rounds": 2, "eval_gap": 1})
            config_path.write_text(json.dumps(config), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "missing or unexpected rounds"):
                load_run(run_dir)

    def test_incompatible_partitions_cannot_be_silently_compared(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = self._write_run(
                root,
                "first",
                algorithm="FedAS",
                variant="official",
                accuracies=[0.2],
            )
            second = self._write_run(
                root,
                "second",
                algorithm="FedAS",
                variant="pg",
                accuracies=[0.3],
            )
            for path, dataset in ((first, "partition-a"), (second, "partition-b")):
                config_path = path / "config.json"
                config = json.loads(config_path.read_text(encoding="utf-8"))
                config["dataset"] = dataset
                config_path.write_text(json.dumps(config), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "dataset"):
                validate_compatible_runs([load_run(first), load_run(second)])


if __name__ == "__main__":
    unittest.main()
