from argparse import Namespace
import unittest


from system.utils.experiment_config import (
    build_run_id,
    configure_cuda_visibility,
    parse_bool,
    resolved_run_config,
    sanitize_run_name,
    should_train_after_evaluation,
    validate_runtime_config,
)


class ExperimentConfigTests(unittest.TestCase):
    def test_run_id_is_stable_and_changes_with_meaningful_config(self) -> None:
        config = {
            "dataset": "Cifar10_dir_n20_a0p1_s0_tr0p75_unbalanced",
            "algorithm": "FedAS",
            "fedas_variant": "official",
            "join_ratio": 0.6,
            "seed": 0,
        }

        self.assertEqual(build_run_id(config), build_run_id(dict(reversed(list(config.items())))))
        changed = dict(config, join_ratio=0.2)
        self.assertNotEqual(build_run_id(config), build_run_id(changed))

    def test_run_name_is_sanitized_for_directory_use(self) -> None:
        self.assertEqual("fedas-pg-p-0.2", sanitize_run_name(" FedAS PG / P=0.2 "))
        self.assertEqual("run", sanitize_run_name("***"))
        self.assertEqual("run", sanitize_run_name("../../"))

    def test_boolean_parser_handles_true_and_false_literals(self) -> None:
        for value in ("true", "TRUE", "1", "yes", "on"):
            self.assertTrue(parse_bool(value))
        for value in ("false", "FALSE", "0", "no", "off"):
            self.assertFalse(parse_bool(value))
        with self.assertRaises(ValueError):
            parse_bool("sometimes")

    def test_runtime_validation_rejects_unknown_variant_and_negative_lambda(self) -> None:
        with self.assertRaises(ValueError):
            validate_runtime_config("unknown", 0.0)
        with self.assertRaises(ValueError):
            validate_runtime_config("pg", -0.1)
        validate_runtime_config("official", 0.0)

    def test_resolved_config_excludes_runtime_model_objects(self) -> None:
        args = Namespace(
            dataset="Cifar10",
            model=object(),
            head=object(),
            seed=0,
            join_ratio=0.6,
            deterministic=True,
        )

        resolved = resolved_run_config(args)

        self.assertEqual(0, resolved["seed"])
        self.assertEqual(0.6, resolved["join_ratio"])
        self.assertNotIn("model", resolved)
        self.assertNotIn("head", resolved)

    def test_cuda_visibility_preserves_explicit_environment_choice(self) -> None:
        environment = {"CUDA_VISIBLE_DEVICES": "1"}
        value, inherited = configure_cuda_visibility("0", environment)
        self.assertEqual("1", value)
        self.assertTrue(inherited)
        self.assertEqual("1", environment["CUDA_VISIBLE_DEVICES"])

        environment = {}
        value, inherited = configure_cuda_visibility("0", environment)
        self.assertEqual("0", value)
        self.assertFalse(inherited)
        self.assertEqual("0", environment["CUDA_VISIBLE_DEVICES"])

    def test_final_evaluation_does_not_start_an_extra_training_round(self) -> None:
        self.assertTrue(should_train_after_evaluation(0, 40))
        self.assertTrue(should_train_after_evaluation(39, 40))
        self.assertFalse(should_train_after_evaluation(40, 40))


if __name__ == "__main__":
    unittest.main()
