from argparse import Namespace
import unittest


from system.flcore.servers.fedas_variants import (
    apply_fedas_variant,
    resolve_fedas_variant,
    sample_weight_diagnostics,
)


class FedASVariantTests(unittest.TestCase):
    def test_every_named_variant_maps_to_exact_modules(self) -> None:
        expected = {
            "base": (False, False, False),
            "pa": (True, False, False),
            "cs": (False, True, False),
            "official": (True, True, False),
            "pg": (True, True, True),
        }

        actual = {
            name: (settings.use_pa, settings.use_cs, settings.use_pg)
            for name, settings in (
                (name, resolve_fedas_variant(name)) for name in expected
            )
        }

        self.assertEqual(expected, actual)

    def test_unknown_variant_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            resolve_fedas_variant("mystery")

    def test_variant_settings_drive_upstream_disable_flags(self) -> None:
        args = Namespace(fedas_variant="pa", wo_local=True, wo_global=False)

        settings = apply_fedas_variant(args)

        self.assertTrue(settings.use_pa)
        self.assertFalse(settings.use_cs)
        self.assertFalse(args.wo_local)
        self.assertTrue(args.wo_global)

    def test_sample_weight_ablation_diagnostics_record_actual_weights(self) -> None:
        rows = sample_weight_diagnostics(
            round_index=3,
            client_ids=[1, 4],
            weights=[0.25, 0.75],
            fim_values=[2.0, 5.0],
        )
        self.assertEqual([1, 4], [row["client_id"] for row in rows])
        self.assertEqual([0.25, 0.75], [row["aggregation_weight"] for row in rows])
        self.assertEqual([2.0, 5.0], [row["fim"] for row in rows])
        self.assertTrue(
            all(row["fallback_reason"] == "sample_count_aggregation" for row in rows)
        )

        with self.assertRaises(ValueError):
            sample_weight_diagnostics(3, [1], [1.0, 0.0], [2.0])


if __name__ == "__main__":
    unittest.main()
