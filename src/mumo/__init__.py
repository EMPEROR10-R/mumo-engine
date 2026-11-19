"""Convenient public API for mumo-engine."""

from __future__ import annotations

import importlib.util
import inspect
import math
import random
import time
from typing import Dict, List, Optional, Sequence

from advisor import check_device, interpret
from connectors import check_ram_guard, connect_data
from export import to_excel, to_pdf
from mumo_framework import (
    MumoAnalysis,
    MumoEngine,
    MumoParameters,
    __version__,
    analyze_all,
    analyze_dataset,
    autotune_parameters,
    boundary_matrix,
    calculate_boundary_metrics_parallel,
    calculate_gma_k,
    calculate_maei,
    calculate_mbv,
    calculate_mbts,
    calculate_mchi,
    calculate_p_gma,
    calculate_p_gmcsi,
    calculate_p_mbts,
    calculate_p_mpd,
    calculate_p_mpu,
    cumulative_exposure,
    matrix_multiply,
    risk_acceleration,
    risk_velocity,
)
from visualize import plot_analysis


_OPTIONAL_EXTRAS = {
    "fast": ("numpy", "numba"),
    "plot": ("matplotlib",),
    "export": ("openpyxl", "reportlab"),
    "cloud": ("fsspec", "s3fs", "gcsfs"),
    "db": ("sqlalchemy",),
    "data": ("pandas", "pyarrow", "openpyxl"),
}


def _extra_status() -> List[str]:
    lines = ["Optional extras:"]
    for extra, modules in _OPTIONAL_EXTRAS.items():
        missing = [name for name in modules if importlib.util.find_spec(name) is None]
        status = "active" if not missing else "missing " + ", ".join(missing)
        lines.append(
            "  [{}] {} — pip install \"mumo-engine[{}]\"".format(
                extra, status, extra
            )
        )
    return lines


def guide(topic: Optional[str] = None) -> str:
    """Print and return a quickstart guide, optionally focused on a topic."""
    normalized = None if topic is None else topic.strip().lower()
    if normalized not in (None, "r", "enterprise"):
        raise ValueError('topic must be None, "r", or "enterprise"')
    names = (
        "analyze_dataset",
        "analyze_all",
        "calculate_p_mpu",
        "calculate_p_mpd",
        "calculate_p_gma",
        "calculate_mbv",
        "connect_data",
        "sample_data",
    )
    api = {
        "analyze_dataset": analyze_dataset,
        "analyze_all": analyze_all,
        "calculate_p_mpu": calculate_p_mpu,
        "calculate_p_mpd": calculate_p_mpd,
        "calculate_p_gma": calculate_p_gma,
        "calculate_mbv": calculate_mbv,
        "connect_data": connect_data,
        "sample_data": sample_data,
    }
    lines = [
        "mumo-engine {} quickstart".format(__version__),
        "Install the zero-dependency core: python -m pip install mumo-engine",
        "Import: from mumo import analyze_dataset, connect_data, sample_data",
        "Signatures:",
    ]
    lines.extend("  {}{}".format(name, inspect.signature(api[name])) for name in names)
    lines.extend(
        [
            "Copy/paste (three lines):",
            "from mumo import analyze_dataset, sample_data",
            "result = analyze_dataset(sample_data(rows=100), k=5)",
            "print(result.metrics['P-MPU'], result.diagnostics['MI_vs_MBV'])",
            "Use result.explanations with analyze_dataset(..., explain=True), or call analyze_all(...).",
        ]
    )
    lines.extend(_extra_status())
    if normalized == "r":
        lines.extend(
            [
                "R guide: install R package reticulate, install mumo-engine in the",
                "Python environment selected by reticulate, then source examples/mumo_bridge.R.",
                "The bridge exposes mumo_analyze(), mumo_formulas(), mumo_report(),",
                "and mumo_compare().",
            ]
        )
    elif normalized == "enterprise":
        lines.extend(
            [
                "Enterprise guide: feed connect_data(...) directly to a primary",
                "boundary formula for bounded-memory streaming. Full exact reports",
                "retain finite observations for core order-statistic formulas.",
                "Use check_device() for a chunk-size recommendation and analyze_all()",
                "for the complete diagnostic output.",
            ]
        )
    else:
        lines.extend(
            [
                "Streaming example: values = connect_data('prices.csv', column='close')",
                "print(calculate_p_mpu(values, k=50, alpha=0.7))",
                "For all formulas and exact signatures, call list_formulas().",
            ]
        )
    output = "\n".join(lines)
    print(output)
    return output


quickstart = guide


def list_formulas() -> str:
    """Print and return active formula notation, meaning, imports, and usage."""
    rows = [
        (
            "P-MPU",
            "alpha*mean(top_k) + (1-alpha)*mean(rest)",
            "Upper boundary blending the top-k slice with its remainder.",
            "calculate_p_mpu(data, k=5, alpha=0.7)",
        ),
        (
            "P-MPD",
            "alpha*mean(bottom_k) + (1-alpha)*mean(rest)",
            "Lower boundary blending the bottom-k slice with its remainder.",
            "calculate_p_mpd(data, k=5, alpha=0.7)",
        ),
        (
            "P-GMA",
            "beta*P-MPU + (1-beta)*P-MPD",
            "Balance of the parametric upper and lower boundaries.",
            "calculate_p_gma(data, k=5, alpha=0.7, beta=0.5)",
        ),
        (
            "GMA-k",
            "mean(upper_k, upper_rest, lower_k, lower_rest)",
            "Average of the generalized upper and lower boundary means.",
            "calculate_gma_k(data, k=5)",
        ),
        (
            "MBV",
            "P-MPU - P-MPD",
            "Signed width of the active risk corridor.",
            "calculate_mbv(data, k=5, alpha=0.7)",
        ),
        (
            "MBTS",
            "((max(data)-min(data))/2 + mean(interior))/2",
            "Boundary tension using the edge range and interior mean.",
            "calculate_mbts(data)",
        ),
        (
            "P-MBTS",
            "((mean(top_k)-mean(bottom_k))/2 + alpha*mean(core_rest))/2",
            "Parametric boundary tension with the remaining core mean.",
            "calculate_p_mbts(data, k=5, alpha=0.7)",
        ),
        (
            "P-GMCSI / CSI / MI",
            "alpha*mean(center_k) + (1-alpha)*mean(outside_center_k)",
            "Core Truth reference, also used as MI for corridor comparisons.",
            "calculate_p_gmcsi(data, k=5)",
        ),
        (
            "MAEI",
            "gamma*P-GMA + (1-gamma)*P-GMCSI",
            "Blend of parametric boundaries and the centered core reference.",
            "calculate_maei(data, k=5)",
        ),
        (
            "MCHI",
            "gamma*P-MBTS + (1-gamma)*P-GMCSI",
            "Blend of parametric tension and the centered core reference.",
            "calculate_mchi(data, k=5)",
        ),
        (
            "Self-calibration",
            "autotune_parameters(data, fraction=0.05)",
            "Derives bounded k and weights from the observed dataset.",
            "autotune_parameters(data)",
        ),
        (
            "Advanced extensions",
            "risk_velocity, risk_acceleration, cumulative_exposure, matrix operations",
            "Time and multi-dimensional risk calculations.",
            "risk_velocity(mbv_series)",
        ),
    ]
    lines = [
        "Active mumo-engine formulas:",
    ]
    for name, notation, meaning, usage in rows:
        lines.extend(
            [
                "",
                "{}: {}".format(name, notation),
                "  Meaning: {}".format(meaning),
                "  Import: from mumo import {}".format(
                    "risk_velocity" if name == "Advanced extensions" else (
                        "calculate_p_gmcsi" if name == "P-GMCSI / CSI / MI" else
                        "autotune_parameters" if name == "Self-calibration" else
                        "calculate_" + name.lower().replace("-", "_")
                    )
                ),
                "  Usage: {}".format(usage),
            ]
        )
    lines.extend(
        [
            "",
            "Interpretation: MBV > MI means a wide corridor relative to the index;",
            "MI > MBV means the corridor is tight/compressed relative to its baseline.",
            "Compare MPU - CSI with CSI - MPD: the larger upper spread indicates",
            "stronger upside expansion; the larger lower spread indicates heavier",
            "downside exposure.",
        ]
    )
    output = "\n".join(lines)
    print(output)
    return output


def sample_data(kind: str = "noisy_finance", rows: int = 1000) -> List[float]:
    """Return deterministic, dependency-free numeric example data."""
    if isinstance(rows, bool) or not isinstance(rows, int):
        raise TypeError("rows must be an integer")
    if rows < 3:
        raise ValueError("rows must be at least 3")
    generator = random.Random(1729)
    if kind == "noisy_finance":
        return [
            100.0 + index * 0.015 + generator.gauss(0.0, 1.8)
            for index in range(rows)
        ]
    if kind == "iot_spikes":
        return [
            20.0 + generator.gauss(0.0, 0.8) + (14.0 if index % 97 == 0 else 0.0)
            for index in range(rows)
        ]
    if kind == "skewed_sales":
        return [math.exp(generator.gauss(2.2, 0.55)) for _ in range(rows)]
    raise ValueError("kind must be noisy_finance, iot_spikes, or skewed_sales")


def benchmark(rows: int = 100_000) -> Dict[str, float]:
    """Time the primary bounded-heap calculations on generated sample data."""
    data = sample_data(rows=rows)
    size = max(1, min(len(data) // 20, 500))
    started = time.perf_counter()
    p_mpu = calculate_p_mpu(iter(data), size, 0.7)
    p_mpd = calculate_p_mpd(iter(data), size, 0.7)
    elapsed = time.perf_counter() - started
    return {
        "rows": float(rows),
        "k": float(size),
        "elapsed_seconds": elapsed,
        "P-MPU": p_mpu,
        "P-MPD": p_mpd,
        "MBV": p_mpu - p_mpd,
    }


__all__ = [
    "MumoAnalysis",
    "MumoEngine",
    "MumoParameters",
    "__version__",
    "analyze_all",
    "analyze_dataset",
    "autotune_parameters",
    "benchmark",
    "boundary_matrix",
    "calculate_boundary_metrics_parallel",
    "calculate_gma_k",
    "calculate_maei",
    "calculate_mbv",
    "calculate_mbts",
    "calculate_mchi",
    "calculate_p_gma",
    "calculate_p_gmcsi",
    "calculate_p_mbts",
    "calculate_p_mpd",
    "calculate_p_mpu",
    "check_device",
    "check_ram_guard",
    "connect_data",
    "cumulative_exposure",
    "guide",
    "interpret",
    "list_formulas",
    "matrix_multiply",
    "quickstart",
    "risk_acceleration",
    "risk_velocity",
    "sample_data",
    "plot_analysis",
    "to_excel",
    "to_pdf",
]
