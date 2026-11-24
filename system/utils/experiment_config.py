"""Deterministic runtime configuration helpers for FedAS experiments."""

from __future__ import annotations

from argparse import Namespace
import hashlib
import json
import os
import random
import re
from typing import Any, Mapping, MutableMapping


FEDAS_VARIANTS = {"base", "pa", "cs", "official", "pg"}
_RUNTIME_ONLY_FIELDS = {"model", "head"}


def parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "on"}:
        return True
    if normalized in {"false", "0", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value: {value!r}")


def sanitize_run_name(value: str) -> str:
    sanitized = re.sub(r"[^a-z0-9.]+", "-", value.strip().lower())
    while ".." in sanitized:
        sanitized = sanitized.replace("..", "-")
    sanitized = sanitized.strip("-.")
    return sanitized or "run"


def resolved_run_config(args: Namespace) -> dict[str, Any]:
    resolved: dict[str, Any] = {}
    for key, value in vars(args).items():
        if key in _RUNTIME_ONLY_FIELDS:
            continue
        if isinstance(value, (str, int, float, bool)) or value is None:
            resolved[key] = value
        else:
            resolved[key] = str(value)
    return resolved


def build_run_id(config: Mapping[str, Any]) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    label = sanitize_run_name(
        str(config.get("run_name") or config.get("fedas_variant") or config.get("algorithm") or "run")
    )
    return f"{label}-{digest}"


def validate_runtime_config(fedas_variant: str, pg_lambda: float) -> None:
    if fedas_variant not in FEDAS_VARIANTS:
        raise ValueError(
            f"Unsupported FedAS variant {fedas_variant!r}; expected one of {sorted(FEDAS_VARIANTS)}"
        )
    if pg_lambda < 0:
        raise ValueError("pg_lambda must be non-negative")


def configure_cuda_visibility(
    configured_device_id: str,
    environment: MutableMapping[str, str] | None = None,
) -> tuple[str, bool]:
    """Honor an existing CUDA selection, otherwise apply the CLI/config value."""
    target = os.environ if environment is None else environment
    inherited = "CUDA_VISIBLE_DEVICES" in target
    if not inherited:
        target["CUDA_VISIBLE_DEVICES"] = configured_device_id
    return target["CUDA_VISIBLE_DEVICES"], inherited


def should_train_after_evaluation(round_index: int, global_rounds: int) -> bool:
    """Return false for the terminal evaluation at ``global_rounds``."""
    if global_rounds < 0 or not 0 <= round_index <= global_rounds:
        raise ValueError("round_index must be between zero and global_rounds")
    return round_index < global_rounds


def set_global_seed(seed: int, deterministic: bool) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic
