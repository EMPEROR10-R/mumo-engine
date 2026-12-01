"""Device sizing and interpretation helpers."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any, Dict

from .connectors import available_memory_bytes


def check_device() -> Dict[str, Any]:
    memory = available_memory_bytes()
    cpu_count = os.cpu_count() or 1
    chunk_size = 100_000 if memory is None else max(1_000, min(1_000_000, memory // (64 * 1024)))
    return {
        "cpu_count": cpu_count,
        "available_memory_bytes": memory,
        "recommended_chunk_size": int(chunk_size),
        "recommended_mode": "streaming",
        "optional_fast_extra": 'pip install "mumo-engine[fast]"',
    }


def interpret(results: Any, domain: str = "general") -> Dict[str, str]:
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
    corridor = diagnostics.get("corridor")
    spreads = diagnostics.get("core_spreads")
    if not isinstance(corridor, Mapping) or not isinstance(spreads, Mapping):
        raise ValueError("results do not contain corridor and core-spread diagnostics")
    subject, observations = domains[domain]
    ratio = float(corridor.get("corridor_ratio", 0.0))
    admissible = bool(corridor.get("admissible", True))
    if not admissible:
        corridor_text = "The corridor is inverted: alpha is below k/n for the {}.".format(subject)
    elif ratio > 0.5:
        corridor_text = "The corridor is wide relative to the observed range for the {}.".format(subject)
    elif ratio < 0.5:
        corridor_text = "The corridor is tight relative to the observed range for the {}.".format(subject)
    else:
        corridor_text = "The corridor is balanced relative to the observed range for the {}.".format(subject)
    asymmetry = diagnostics.get("asymmetry", {})
    dominant = asymmetry.get("dominant_side") if isinstance(asymmetry, Mapping) else spreads.get("dominant_side")
    if dominant == "upper":
        spread_text = "Upper expansion dominates, suggesting stronger positive-side skew in the {}.".format(observations)
    elif dominant == "lower":
        spread_text = "Lower exposure dominates, suggesting a heavier downside tail in the {}.".format(observations)
    else:
        spread_text = "Upper and lower core-relative spreads are balanced in the {}.".format(observations)
    return {"domain": domain, "corridor": corridor_text, "core_spreads": spread_text}


__all__ = ["check_device", "interpret"]
