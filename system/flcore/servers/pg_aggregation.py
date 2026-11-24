"""Pure participation-gap tracking and FedAS-PG weight calculations."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence


@dataclass(frozen=True)
class WeightResult:
    raw_fim: tuple[float, ...]
    gaps: tuple[int, ...]
    adjusted_scores: tuple[float, ...]
    weights: tuple[float, ...]
    fallback_reason: str | None = None


class ParticipationTracker:
    def __init__(self, client_ids: Iterable[int]) -> None:
        identifiers = tuple(client_ids)
        if not identifiers or len(set(identifiers)) != len(identifiers):
            raise ValueError("client_ids must be non-empty and unique")
        self._last_round: dict[int, int | None] = {
            client_id: None for client_id in identifiers
        }
        self._latest_round = -1

    def gaps(self, selected_ids: Sequence[int], round_index: int) -> dict[int, int]:
        if round_index < 0:
            raise ValueError("round_index must be non-negative")
        result: dict[int, int] = {}
        for client_id in selected_ids:
            if client_id not in self._last_round:
                raise ValueError(f"Unknown client id: {client_id}")
            previous = self._last_round[client_id]
            if previous is not None and round_index < previous:
                raise ValueError("round_index cannot precede a client's last participation")
            result[client_id] = 0 if previous is None else max(0, round_index - previous - 1)
        return result

    def mark_participated(self, selected_ids: Sequence[int], round_index: int) -> None:
        if round_index < self._latest_round:
            raise ValueError("participation rounds must be monotonic")
        self.gaps(selected_ids, round_index)
        for client_id in selected_ids:
            self._last_round[client_id] = round_index
        self._latest_round = round_index


def _normalized_fallback(
    count: int, fallback_weights: Sequence[float] | None
) -> tuple[float, ...]:
    if fallback_weights is not None and len(fallback_weights) == count:
        values = tuple(float(value) for value in fallback_weights)
        total = sum(values)
        if all(math.isfinite(value) and value >= 0 for value in values) and total > 0:
            return tuple(value / total for value in values)
    uniform = 1.0 / count
    return tuple(uniform for _ in range(count))


def participation_gap_weights(
    fim_values: Sequence[float],
    gaps: Sequence[int],
    lambda_: float,
    fallback_weights: Sequence[float] | None = None,
) -> WeightResult:
    if not fim_values:
        raise ValueError("fim_values must be non-empty")
    if len(fim_values) != len(gaps):
        raise ValueError("fim_values and gaps must have the same length")
    if not math.isfinite(lambda_) or lambda_ < 0:
        raise ValueError("lambda_ must be a non-negative finite number")
    if any(gap < 0 for gap in gaps):
        raise ValueError("gaps must be non-negative")

    raw_fim = tuple(float(value) for value in fim_values)
    normalized_gaps = tuple(int(gap) for gap in gaps)
    if any(not math.isfinite(value) or value < 0 for value in raw_fim):
        weights = _normalized_fallback(len(raw_fim), fallback_weights)
        return WeightResult(
            raw_fim,
            normalized_gaps,
            tuple(math.nan for _ in raw_fim),
            weights,
            "invalid_fim",
        )

    adjusted = tuple(
        value / ((1.0 + gap) ** lambda_)
        for value, gap in zip(raw_fim, normalized_gaps)
    )
    total = sum(adjusted)
    if not math.isfinite(total) or total <= 0:
        weights = _normalized_fallback(len(raw_fim), fallback_weights)
        return WeightResult(
            raw_fim,
            normalized_gaps,
            adjusted,
            weights,
            "invalid_adjusted_sum",
        )

    weights = tuple(value / total for value in adjusted)
    return WeightResult(raw_fim, normalized_gaps, adjusted, weights)
