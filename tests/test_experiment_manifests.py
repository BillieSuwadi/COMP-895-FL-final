from pathlib import Path
import unittest


from scripts.run_from_config import expand_runs, load_manifest


ROOT = Path(__file__).resolve().parents[1]


def option_value(command: list[str], option: str) -> str:
    return command[command.index(option) + 1]


class ExperimentManifestTests(unittest.TestCase):
    def test_reproduction_has_exact_paper_configuration(self) -> None:
        runs = expand_runs(load_manifest(ROOT / "configs/cifar10_reproduction.json"))

        self.assertEqual(2, len(runs))
        for command in runs:
            self.assertEqual("20", option_value(command, "--num_clients"))
            self.assertEqual("40", option_value(command, "--global_rounds"))
            self.assertEqual("5", option_value(command, "--local_epochs"))
            self.assertEqual("16", option_value(command, "--batch_size"))
            self.assertEqual("0.005", option_value(command, "--local_learning_rate"))
            self.assertEqual("0.6", option_value(command, "--join_ratio"))
            self.assertEqual("0", option_value(command, "--seed"))
            selected = int(
                float(option_value(command, "--join_ratio"))
                * int(option_value(command, "--num_clients"))
            )
            self.assertEqual(12, selected)

    def test_ablation_expands_exactly_four_variants(self) -> None:
        runs = expand_runs(load_manifest(ROOT / "configs/cifar10_ablation.json"))

        self.assertEqual(
            ["base", "pa", "cs", "official"],
            [option_value(command, "--fedas-variant") for command in runs],
        )

    def test_pg_manifest_declares_two_ratios_and_three_lambdas(self) -> None:
        runs = expand_runs(load_manifest(ROOT / "configs/cifar10_pg.json"))

        combinations = {
            (
                option_value(command, "--join_ratio"),
                option_value(command, "--pg-lambda"),
            )
            for command in runs
            if option_value(command, "--fedas-variant") == "pg"
        }
        self.assertEqual(
            {("0.2", "0.0"), ("0.2", "0.5"), ("0.2", "1.0"),
             ("0.6", "0.0"), ("0.6", "0.5"), ("0.6", "1.0")},
            combinations,
        )
        official_ratios = {
            option_value(command, "--join_ratio")
            for command in runs
            if option_value(command, "--fedas-variant") == "official"
        }
        self.assertEqual({"0.2", "0.6"}, official_ratios)

    def test_unknown_manifest_argument_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            expand_runs({"name": "bad", "runs": [{"name": "bad", "args": {"oops": 1}}]})


if __name__ == "__main__":
    unittest.main()
