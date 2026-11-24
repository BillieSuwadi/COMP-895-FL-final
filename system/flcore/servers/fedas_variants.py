"""Named FedAS module combinations used by experiments and reports."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class VariantSettings:
    use_pa: bool
    use_cs: bool
    use_pg: bool


_VARIANTS = {
    "base": VariantSettings(False, False, False),
    "pa": VariantSettings(True, False, False),
    "cs": VariantSettings(False, True, False),
    "official": VariantSettings(True, True, False),
    "pg": VariantSettings(True, True, True),
}


def resolve_fedas_variant(name: str) -> VariantSettings:
    try:
        return _VARIANTS[name]
    except KeyError as error:
        raise ValueError(
            f"Unknown FedAS variant {name!r}; expected one of {sorted(_VARIANTS)}"
        ) from error


def apply_fedas_variant(args) -> VariantSettings:
    settings = resolve_fedas_variant(args.fedas_variant)
    args.wo_local = not settings.use_pa
    args.wo_global = not settings.use_cs
    return settings


def sample_weight_diagnostics(
    round_index: int,
    client_ids: Sequence[int],
    weights: Sequence[float],
    fim_values: Sequence[float],
) -> list[dict[str, object]]:
    if not (len(client_ids) == len(weights) == len(fim_values)):
        raise ValueError("client_ids, weights, and fim_values must have equal lengths")
    return [
        {
            "round": round_index,
            "client_id": client_id,
            "fim": fim,
            "aggregation_weight": weight,
            "fallback_reason": "sample_count_aggregation",
        }
        for client_id, weight, fim in zip(client_ids, weights, fim_values)
    ]
