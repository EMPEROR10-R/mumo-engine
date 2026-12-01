"""Convenient public API for mumo-engine."""

from __future__ import annotations

import importlib.util
import inspect
import random
import time
from typing import Dict, List, Optional

from mumo_framework import (
    ALERT_RANGE_TOLERANCE,
    ASYMMETRY_AMBER_THRESHOLD,
    CorridorInversionWarning,
    MumoAnalysis,
    MumoEngine,
    MumoParameters,
    RollingMumo,
    __version__,
    alpha_floor,
    analyze_all,
    analyze_dataset,
    asymmetry_index,
    autotune_parameters,
    boundary_grid,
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
    corridor_ratio,
    cumulative_exposure,
    excess_exposure,
    matrix_multiply,
    risk_acceleration,
    risk_velocity,
    shortfall_exposure,
)
from .advisor import check_device, interpret
from .connectors import check_ram_guard, connect_data, available_memory_bytes
from .export import to_excel, to_pdf
from .visualize import plot_analysis


_OPTIONAL_EXTRAS = {
    "fast": ("numpy", "numba"),
    "plot": ("matplotlib",),
    "export": ("openpyxl", "reportlab"),
    "cloud": ("fsspec", "s3fs", "gcsfs"),
    "db": ("sqlalchemy",),
    "data": ("pandas", "pyarrow", "openpyxl", "xlrd"),
}


def _extra_status() -> List[str]:
    lines = ["Optional extras:"]
    for extra, modules in _OPTIONAL_EXTRAS.items():
        missing = [name for name in modules if importlib.util.find_spec(name) is None]
        status = "active" if not missing else "missing " + ", ".join(missing)
        lines.append("  [{}] {} — pip install \"mumo-engine[{}]\"".format(extra, status, extra))
    return lines


def guide(topic: Optional[str] = None) -> str:
    """Print and return a quickstart guide."""
    normalized = None if topic is None else topic.strip().lower()
    if normalized not in (None, "r", "enterprise"):
        raise ValueError('topic must be None, "r", or "enterprise"')
    names = (
        "analyze_dataset", "analyze_all", "calculate_p_mpu", "calculate_p_mpd",
        "calculate_p_gma", "calculate_mbv", "corridor_ratio", "asymmetry_index",
    )
    api = {
        "analyze_dataset": analyze_dataset,
        "analyze_all": analyze_all,
        "calculate_p_mpu": calculate_p_mpu,
        "calculate_p_mpd": calculate_p_mpd,
        "calculate_p_gma": calculate_p_gma,
        "calculate_mbv": calculate_mbv,
        "corridor_ratio": corridor_ratio,
        "asymmetry_index": asymmetry_index,
    }
    lines = [
        "mumo-engine {} quickstart".format(__version__),
        "Install the zero-dependency core: python -m pip install mumo-engine",
        "Import: from mumo import analyze_dataset, connect_data, sample_data",
        "Signatures:",
    ]
    lines.extend("  {}{}".format(name, inspect.signature(api[name])) for name in names)
    lines.extend([
        "Copy/paste:",
        "from mumo import analyze_dataset",
        "result = analyze_dataset([12.0, 15.2, 11.8, 45.0, 14.1], k=1)",
        "print(result.metrics['P-MPU'], result.diagnostics['corridor'])",
        "P-MBTS = alpha*H + (1-alpha)*Q, H=(T+-T-)/2.",
        "Alpha is admissible only at alpha >= k/n.",
        "Corridor Ratio = MBV/range; AI=(P-MPU+P-MPD-2*CSI)/(2*range).",
        "MI vs. MBV is deprecated and is not used for decisions.",
    ])
    lines.extend(_extra_status())
    if normalized == "r":
        lines.extend([
            "R guide: install reticulate and source examples/mumo_bridge.R.",
            "The bridge imports mumo lazily and exposes mumo_analyze(),",
            "mumo_formulas(), mumo_report(), and mumo_compare().",
        ])
    elif normalized == "enterprise":
        lines.extend([
            "Use analyze_all() for exact reports and calculate_boundary_metrics_parallel",
            "for streamed chunks. Streamed entry points require explicit k and alpha.",
        ])
    return "\n".join(lines)


quickstart = guide


def list_formulas() -> str:
    """Print and return the 1.2.0 formula catalog."""
    rows = [
        ("P-MPU", "alpha*T+ + (1-alpha)*R+", "Upper tilt", "calculate_p_mpu(data, k, alpha)"),
        ("P-MPD", "alpha*T- + (1-alpha)*R-", "Lower tilt", "calculate_p_mpd(data, k, alpha)"),
        ("P-GMA", "beta*P-MPU + (1-beta)*P-MPD", "Balanced boundaries", "calculate_p_gma(data, k, alpha, beta)"),
        ("GMA-k", "(T+ + R+ + T- + R-)/4", "Four-boundary mean", "calculate_gma_k(data, k)"),
        ("MBV", "P-MPU-P-MPD", "Signed corridor width; admissible iff alpha >= k/n", "calculate_mbv(data, k, alpha)"),
        ("P-MBTS", "alpha*H+(1-alpha)*Q, H=(T+-T-)/2", "Parametric boundary tension", "calculate_p_mbts(data, k, alpha)"),
        ("P-GMCSI / CSI / MI", "alpha*C+(1-alpha)*O", "Symmetric centered core and remainder", "calculate_p_gmcsi(data, k, alpha)"),
        ("MAEI", "gamma*P-GMA+(1-gamma)*P-GMCSI", "Generalized mean blend", "calculate_maei(data, k, alpha, beta, gamma)"),
        ("MCHI", "gamma*P-MBTS+(1-gamma)*P-GMCSI", "Tension/core blend", "calculate_mchi(data, k, alpha, gamma)"),
        ("Tilt form", "mu+(alpha-k/n)*(C-O)", "Neutral value at alpha=k/n", "alpha_floor(n,k)"),
        ("CR", "MBV/range", "Corridor tight/wide relative to observed range", "corridor_ratio(data, k, alpha)"),
        ("AI", "(P-MPU+P-MPD-2*CSI)/(2*range)", "Upper/lower asymmetry", "asymmetry_index(data, k, alpha)"),
    ]
    lines = ["Active mumo-engine formulas:"]
    for name, notation, meaning, usage in rows:
        lines.extend([
            "",
            "{}: {}".format(name, notation),
            "  Meaning: {}".format(meaning),
            "  Usage: {}".format(usage),
        ])
    lines.extend([
        "",
        "MBTS = ((x(n)-x(1))/2 + mean(x(2..n-1)))/2.",
        "Core spreads: MPU - CSI and CSI - MPD.",
        "The deprecated MI vs. MBV comparison is not used for decisions.",
    ])
    output = "\n".join(lines)
    print(output)
    return output


def sample_data(kind: str = "noisy_finance", rows: int = 1000) -> List[float]:
    if kind not in ("noisy_finance", "iot_spikes", "skewed_sales"):
        raise ValueError("kind must be noisy_finance, iot_spikes, or skewed_sales")
    if isinstance(rows, bool) or not isinstance(rows, int):
        raise TypeError("rows must be an integer")
    if rows < 3:
        raise ValueError("rows must be at least 3")
    import random
    generator = random.Random(1729)
    if kind == "noisy_finance":
        return [100.0 + index * 0.015 + generator.gauss(0.0, 1.8) for index in range(rows)]
    if kind == "iot_spikes":
        return [20.0 + generator.gauss(0.0, 0.8) + (14.0 if index % 97 == 0 else 0.0) for index in range(rows)]
    return [__import__("math").exp(generator.gauss(2.2, 0.55)) for _ in range(rows)]


def benchmark(rows: int = 100_000) -> Dict[str, float]:
    data = sample_data(rows=rows)
    size = max(1, min(len(data) // 20, 500))
    started = time.perf_counter()
    upper = calculate_p_mpu(data, size, 0.7)
    lower = calculate_p_mpd(data, size, 0.7)
    elapsed = time.perf_counter() - started
    return {"rows": float(rows), "k": float(size), "elapsed_seconds": elapsed, "P-MPU": upper, "P-MPD": lower, "MBV": upper - lower}


__all__ = [
    "ALERT_RANGE_TOLERANCE", "ASYMMETRY_AMBER_THRESHOLD",
    "CorridorInversionWarning", "MumoAnalysis", "MumoEngine", "MumoParameters", "RollingMumo",
    "__version__", "alpha_floor", "analyze_all", "analyze_dataset", "asymmetry_index",
    "autotune_parameters", "available_memory_bytes", "benchmark", "boundary_grid",
    "boundary_matrix", "calculate_boundary_metrics_parallel", "calculate_gma_k",
    "calculate_maei", "calculate_mbv", "calculate_mbts", "calculate_mchi",
    "calculate_p_gma", "calculate_p_gmcsi", "calculate_p_mbts", "calculate_p_mpd",
    "calculate_p_mpu", "check_device", "check_ram_guard", "connect_data", "corridor_ratio",
    "cumulative_exposure", "excess_exposure", "guide", "interpret", "list_formulas",
    "matrix_multiply", "plot_analysis", "quickstart", "risk_acceleration", "risk_velocity",
    "sample_data", "shortfall_exposure", "to_excel", "to_pdf",
]
