import builtins
import importlib
import unittest
from unittest.mock import patch


class OptionalDependencyTests(unittest.TestCase):
    def test_privacy_module_import_does_not_require_opacus(self):
        module = importlib.import_module("system.utils.privacy")
        self.assertTrue(callable(module.initialize_dp))

    def test_enabling_dp_without_opacus_has_actionable_error(self):
        module = importlib.import_module("system.utils.privacy")
        original_import = builtins.__import__

        def reject_opacus(name, *args, **kwargs):
            if name == "opacus":
                raise ImportError("test missing dependency")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=reject_opacus):
            with self.assertRaisesRegex(RuntimeError, "pip install opacus"):
                module.initialize_dp(object(), object(), object(), 1.0)


if __name__ == "__main__":
    unittest.main()
