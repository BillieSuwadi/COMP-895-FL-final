import math
import unittest


from system.flcore.servers.pg_aggregation import (
    ParticipationTracker,
    participation_gap_weights,
)


class ParticipationTrackerTests(unittest.TestCase):
    def test_first_and_consecutive_participation_have_zero_gap(self) -> None:
        tracker = ParticipationTracker([0, 1])

        self.assertEqual({0: 0}, tracker.gaps([0], 0))
        tracker.mark_participated([0], 0)
        self.assertEqual({0: 0}, tracker.gaps([0], 1))

    def test_skipped_rounds_are_counted_exactly(self) -> None:
        tracker = ParticipationTracker([0])
        tracker.mark_participated([0], 1)

        self.assertEqual({0: 2}, tracker.gaps([0], 4))

    def test_unknown_client_or_non_monotonic_update_is_rejected(self) -> None:
        tracker = ParticipationTracker([0])
        with self.assertRaises(ValueError):
            tracker.gaps([3], 0)
        tracker.mark_participated([0], 2)
        with self.assertRaises(ValueError):
            tracker.mark_participated([0], 1)


class ParticipationGapWeightTests(unittest.TestCase):
    def test_lambda_zero_matches_normalized_fim(self) -> None:
        result = participation_gap_weights([2.0, 6.0], [0, 7], lambda_=0.0)

        self.assertEqual((0.25, 0.75), result.weights)
        self.assertIsNone(result.fallback_reason)

    def test_positive_lambda_penalizes_larger_gap(self) -> None:
        result = participation_gap_weights([4.0, 4.0], [0, 3], lambda_=1.0)

        self.assertEqual((0.8, 0.2), result.weights)
        self.assertAlmostEqual(1.0, sum(result.weights))

    def test_invalid_fim_uses_normalized_fallback(self) -> None:
        result = participation_gap_weights(
            [math.nan, 2.0], [0, 0], lambda_=0.5, fallback_weights=[1.0, 3.0]
        )

        self.assertEqual((0.25, 0.75), result.weights)
        self.assertEqual("invalid_fim", result.fallback_reason)

    def test_zero_fim_sum_uses_uniform_fallback(self) -> None:
        result = participation_gap_weights([0.0, 0.0], [0, 1], lambda_=1.0)

        self.assertEqual((0.5, 0.5), result.weights)
        self.assertEqual("invalid_adjusted_sum", result.fallback_reason)

    def test_invalid_inputs_are_rejected(self) -> None:
        invalid_calls = (
            lambda: participation_gap_weights([1.0], [0, 1], 1.0),
            lambda: participation_gap_weights([1.0], [-1], 1.0),
            lambda: participation_gap_weights([1.0], [0], -0.1),
            lambda: participation_gap_weights([], [], 1.0),
        )

        for call in invalid_calls:
            with self.subTest(call=call), self.assertRaises(ValueError):
                call()


if __name__ == "__main__":
    unittest.main()
