import importlib
from pathlib import Path
import sys
import types
import unittest


SYSTEM_DIR = Path(__file__).resolve().parents[1] / "system"
if str(SYSTEM_DIR) not in sys.path:
    sys.path.insert(0, str(SYSTEM_DIR))


class FakeData:
    def __init__(self, value: float) -> None:
        self.value = value

    def zero_(self) -> None:
        self.value = 0.0


class FakeParameter:
    def __init__(self, value: float) -> None:
        self.data = FakeData(value)


class FakeModel:
    def __init__(self, value: float) -> None:
        self.parameter = FakeParameter(value)

    def parameters(self):
        return [self.parameter]


class FakeFedAS:
    def add_parameters(self, weight: float, client_model: FakeModel) -> None:
        self.global_model.parameter.data.value += (
            weight * client_model.parameter.data.value
        )


fake_serveras = types.ModuleType("flcore.servers.serveras")
fake_serveras.FedAS = FakeFedAS
sys.modules.setdefault("flcore.servers.serveras", fake_serveras)
FedASPG = importlib.import_module("flcore.servers.serveraspg").FedASPG
ParticipationTracker = importlib.import_module(
    "flcore.servers.pg_aggregation"
).ParticipationTracker


class FedASPGIntegrationTests(unittest.TestCase):
    def test_lambda_zero_matches_fim_weighted_model_aggregation(self) -> None:
        server = FedASPG.__new__(FedASPG)
        server.uploaded_ids = [0, 1]
        server.uploaded_models = [FakeModel(10.0), FakeModel(20.0)]
        server.uploaded_weights = [0.5, 0.5]
        server.clients = [
            types.SimpleNamespace(fim_trace_history=[1.0]),
            types.SimpleNamespace(fim_trace_history=[3.0]),
        ]
        server.current_round = 0
        server.pg_lambda = 0.0
        server.participation_tracker = ParticipationTracker([0, 1])
        server.last_aggregation_diagnostics = []

        server.aggregate_wrt_fisher()

        self.assertAlmostEqual(17.5, server.global_model.parameter.data.value)
        self.assertEqual(
            [0.25, 0.75],
            [row["aggregation_weight"] for row in server.last_aggregation_diagnostics],
        )
        self.assertEqual(
            [0, 0],
            [row["participation_gap"] for row in server.last_aggregation_diagnostics],
        )


if __name__ == "__main__":
    unittest.main()
