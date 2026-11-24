import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


from system.utils.experiment_logger import ExperimentLogger, _partition_metadata


class ExperimentLoggerTests(unittest.TestCase):
    def test_existing_run_is_not_overwritten(self) -> None:
        with TemporaryDirectory() as directory:
            first = ExperimentLogger(Path(directory), "same-run", {"seed": 0})
            second = ExperimentLogger(Path(directory), "same-run", {"seed": 0})

            self.assertEqual("same-run", first.run_dir.name)
            self.assertEqual("same-run-r02", second.run_dir.name)
            self.assertTrue((first.run_dir / "config.json").is_file())
            self.assertTrue((second.run_dir / "config.json").is_file())

    def test_round_metrics_keep_weighted_and_macro_values_distinct(self) -> None:
        with TemporaryDirectory() as directory:
            logger = ExperimentLogger(Path(directory), "metrics", {"seed": 0})
            logger.log_round(
                {
                    "round": 0,
                    "weighted_test_accuracy": 0.8,
                    "macro_test_accuracy": 0.7,
                    "std_test_accuracy": 0.1,
                    "weighted_train_loss": 1.2,
                    "test_auc": 0.9,
                    "elapsed_seconds": 2.5,
                    "selected_client_ids": [1, 3],
                }
            )

            with (logger.run_dir / "round_metrics.csv").open(newline="", encoding="utf-8") as handle:
                row = next(csv.DictReader(handle))

            self.assertEqual("0.8", row["weighted_test_accuracy"])
            self.assertEqual("0.7", row["macro_test_accuracy"])
            self.assertEqual("[1, 3]", row["selected_client_ids"])

    def test_aggregation_records_include_pg_fields(self) -> None:
        with TemporaryDirectory() as directory:
            logger = ExperimentLogger(Path(directory), "pg", {"fedas_variant": "pg"})
            logger.log_aggregation(
                [
                    {
                        "round": 2,
                        "client_id": 4,
                        "fim": 3.0,
                        "participation_gap": 1,
                        "adjusted_score": 1.5,
                        "aggregation_weight": 0.6,
                        "pg_lambda": 1.0,
                        "fallback_reason": None,
                    }
                ]
            )

            with (logger.run_dir / "aggregation_weights.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                row = next(csv.DictReader(handle))

            self.assertEqual("1", row["participation_gap"])
            self.assertEqual("1.0", row["pg_lambda"])
            self.assertEqual("", row["fallback_reason"])

    def test_summary_round_trips_as_json(self) -> None:
        with TemporaryDirectory() as directory:
            logger = ExperimentLogger(Path(directory), "summary", {"seed": 0})
            logger.write_summary({"best_accuracy": 0.91, "best_round": 37})

            summary = json.loads(
                (logger.run_dir / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual({"best_accuracy": 0.91, "best_round": 37}, summary)

    def test_artifacts_are_scoped_to_the_unique_run_directory(self) -> None:
        with TemporaryDirectory() as directory:
            logger = ExperimentLogger(Path(directory), "artifacts", {"seed": 0})
            self.assertEqual(
                logger.run_dir / "global_model.pt",
                logger.artifact_path("global_model.pt"),
            )
            with self.assertRaises(ValueError):
                logger.artifact_path("../outside.pt")

    def test_config_records_runtime_provenance_keys(self) -> None:
        with TemporaryDirectory() as directory:
            logger = ExperimentLogger(Path(directory), "metadata", {"seed": 0})
            config = json.loads(
                (logger.run_dir / "config.json").read_text(encoding="utf-8")
            )
            for key in (
                "python_version",
                "pytorch_version",
                "pytorch_cuda_runtime",
                "cuda_available",
                "cuda_device_names",
                "git_sha",
                "git_dirty",
                "git_code_dirty",
            ):
                self.assertIn(key, config)

    def test_partition_manifest_is_embedded_when_available(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            partition = root / "dataset" / "partition-name"
            partition.mkdir(parents=True)
            expected = {"num_clients": 20, "alpha": 0.1, "seed": 0}
            (partition / "config.json").write_text(
                json.dumps(expected), encoding="utf-8"
            )

            metadata = _partition_metadata(root, {"dataset": "partition-name"})

            self.assertEqual(expected, metadata["partition_manifest"])
            self.assertEqual(
                "dataset/partition-name/config.json",
                metadata["partition_manifest_path"],
            )


if __name__ == "__main__":
    unittest.main()
