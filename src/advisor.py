"""Device sizing and plain-language interpretation helpers."""

from __future__ import annotations

import os
from typing import Any, Dict, Mapping

from connectors import available_memory_bytes


def check_device() -> Dict[str, Any]:
    """Report CPU/RAM availability and conservative streaming recommendations."""
    memory = available_memory_bytes()
    cpu_count = os.cpu_count() or 1
    chunk_size = 100_000 if memory is None else max(
        1_000, min(1_000_000, memory // (64 * 1024))
    )
    return {
        "cpu_count": cpu_count,
        "available_memory_bytes": memory,
        "recommended_chunk_size": int(chunk_size),
        "recommended_mode": "streaming",
        "optional_fast_extra": 'pip install "mumo-engine[fast]"',
    }


def interpret(results: Any, domain: str = "general") -> Dict[str, str]:
    """Translate corridor and core-spread diagnostics for a selected domain."""
    domains = {
        "general": ("system", "data"),
        "finance": ("market", "returns"),
        "iot_device": ("device", "sensor"),
        "manufacturing": ("process", "measurements"),
        "research": ("experiment", "observations"),
    }
    if domain not in domains:
        raise ValueError("domain must be one of: {}".format(", ".join(domains)))
    diagnostics = getattr(results, "diagnostics", results)
    if not isinstance(diagnostics, Mapping):
        raise TypeError("results must be a MumoAnalysis or diagnostics mapping")
    corridor = diagnostics.get("MI_vs_MBV")
    spreads = diagnostics.get("core_spreads")
    if not isinstance(corridor, Mapping) or not isinstance(spreads, Mapping):
        raise ValueError("results do not contain MI/MBV and core-spread diagnostics")
    subject, observations = domains[domain]
    comparison = corridor.get("comparison")
    dominant = spreads.get("dominant_side")
    corridor_text = (
        "The corridor is wide relative to the index: dispersion or tail exposure "
        "is elevated for the {}.".format(subject)
        if comparison == "MBV > MI"
        else "The corridor is tight relative to the index: the baseline is concentrated "
        "or high relative to its width for the {}.".format(subject)
        if comparison == "MI > MBV"
        else "The index and corridor width are equal for the {}.".format(subject)
    )
    spread_text = (
        "Upper expansion dominates, suggesting stronger positive-side skew in the {}."
        .format(observations)
        if dominant == "upper"
        else "Lower exposure dominates, suggesting a heavier downside tail in the {}."
        .format(observations)
        if dominant == "lower"
        else "Upper and lower core-relative spreads are balanced in the {}."
        .format(observations)
    )
    return {
        "domain": domain,
        "corridor": corridor_text,
        "core_spreads": spread_text,
    }


__all__ = ["check_device", "interpret"]
