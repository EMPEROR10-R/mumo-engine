"""Convenient public API for mumo-engine."""

from __future__ import annotations

import importlib.util
import inspect
import time
from typing import Any, Callable, Dict, List, Optional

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
    calculate_gma,
    calculate_gma_k,
    calculate_maei,
    calculate_mbts,
    calculate_mbv,
    calculate_mchi,
    calculate_mpd,
    calculate_mpu,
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
from .connectors import available_memory_bytes, check_ram_guard, connect_data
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
        "analyze_dataset", "analyze_all", "calculate_mpu", "calculate_mpd",
        "calculate_gma", "calculate_p_mpu", "calculate_p_mpd", "calculate_p_gma",
        "calculate_mbv", "corridor_ratio", "asymmetry_index",
    )
    api: Dict[str, Callable[..., Any]] = {
        "analyze_dataset": analyze_dataset,
        "analyze_all": analyze_all,
        "calculate_mpu": calculate_mpu,
        "calculate_mpd": calculate_mpd,
        "calculate_gma": calculate_gma,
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
        "P-MPU = (p*top+(2-p)*rest)/2; p=2*alpha.",
        "P-MPD = (p*bottom+(2-p)*rest)/2; p=2*alpha.",
        "P-GMA = (P-MPU+P-MPD)/2.",
        "P-MBTS = (p*H+(2-p)*Q)/2, H=(T+-T-)/2.",
        "P-GMCSI = (p*C+(2-p)*O)/2; p=2*alpha.",
        "Valid width only when p >= 2*k/n.",
        "Corridor Ratio = MBV/range; AI=(P-MPU+P-MPD-2*CSI)/(2*range).",
        "MI is basic MPU-MPD; MBV is parametric P-MPU-P-MPD.",
        "beta is accepted for compatibility but does not affect 2.0.0 formulas.",
        "Descriptive summaries, not forecasts or probabilities, and not outlier-proof.",
        "MBV does not replace standard deviation.",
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


def compare(
    source,
    column=None,
    k=None,
    alpha=None,
    gamma=None,
    stability=False,
    bootstrap_samples=200,
    seed=1729,
):
    """Run the Mumo comparison without importing the adapter until requested."""
    from mumo_compare import compare as compare_source

    return compare_source(
        source,
        column,
        k,
        alpha,
        gamma,
        stability,
        bootstrap_samples,
        seed,
    )


def report(
    source,
    column=None,
    k=None,
    alpha=None,
    gamma=None,
    technical=False,
    stability=False,
    bootstrap_samples=200,
    seed=1729,
):
    """Return a readable Mumo comparison report."""
    from mumo_compare import report as report_source

    return report_source(
        source,
        column,
        k,
        alpha,
        gamma,
        technical,
        stability,
        bootstrap_samples,
        seed,
    )


def list_formulas() -> str:
    """Print and return the 2.0.0 formula catalog."""
    rows = [
        ("MPU", "(mean(top k)+mean(rest))/2", "Equal-trust upper value", "calculate_mpu(data, k=1)", "k"),
        ("MPD", "(mean(bottom k)+mean(rest))/2", "Equal-trust lower value", "calculate_mpd(data, k=1)", "k"),
        ("GMA", "(MPU+MPD)/2", "Equal-trust balance", "calculate_gma(data, k=1)", "k"),
        ("P-MPU", "(p*mean(top k)+(2-p)*mean(rest))/2", "Adjustable upper value", "calculate_p_mpu(data, k, alpha)", "k, alpha, p=2*alpha"),
        ("P-MPD", "(p*mean(bottom k)+(2-p)*mean(rest))/2", "Adjustable lower value", "calculate_p_mpd(data, k, alpha)", "k, alpha, p=2*alpha"),
        ("P-GMA", "(P-MPU+P-MPD)/2", "Adjustable balance", "calculate_p_gma(data, k, alpha)", "k, alpha, p=2*alpha"),
        ("MBV", "P-MPU-P-MPD", "Signed corridor width", "calculate_mbv(data, k, alpha)", "k, alpha, p=2*alpha"),
        ("P-MBTS", "(p*H+(2-p)*Q)/2", "Adjustable spread and level", "calculate_p_mbts(data, k, alpha)", "k, alpha, p=2*alpha"),
        ("P-GMCSI / CSI", "(p*C+(2-p)*O)/2", "Adjustable centre", "calculate_p_gmcsi(data, k, alpha)", "k, alpha, p=2*alpha"),
        ("Mumo Index (MI)", "basic MPU-MPD", "Basic Mumo Index", "calculate_mbv(data, k=1, alpha=0.5)", "k=1"),
        ("MAEI", "g*P-GMA+(1-g)*P-GMCSI", "Balance/centre blend", "calculate_maei(data, k, alpha, gamma)", "k, alpha, p=2*alpha, g"),
        ("MCHI", "g*P-MBTS+(1-g)*P-GMCSI", "Spread-level/centre blend", "calculate_mchi(data, k, alpha, gamma)", "k, alpha, p=2*alpha, g"),
        ("CR", "MBV/range", "Corridor ratio", "corridor_ratio(data, k, alpha)", "k, alpha, p=2*alpha"),
        ("AI", "(P-MPU+P-MPD-2*P-GMCSI)/(2*range)", "Upper/lower asymmetry", "asymmetry_index(data, k, alpha)", "k, alpha, p=2*alpha"),
    ]
    lines = ["Active mumo-engine formulas:"]
    for name, notation, meaning, usage, parameters in rows:
        lines.extend([
            "",
            "{}: {}".format(name, notation),
            "  Meaning: {}".format(meaning),
            "  Usage: {}".format(usage),
            "  Parameters: {}".format(parameters),
        ])
    lines.extend([
        "",
        "MBTS = ((x(n)-x(1))/2 + mean(x(2..n-1)))/2.",
        "Core spreads: MPU - CSI and CSI - MPD.",
        "MI is basic MPU-MPD; MBV is parametric P-MPU-P-MPD.",
        "beta is accepted for compatibility but does not affect 2.0.0 formulas.",
        "Descriptive summaries, not forecasts or probabilities, and not outlier-proof.",
        "MBV does not replace standard deviation; valid width only when p >= 2*k/n.",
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
    "boundary_matrix", "calculate_boundary_metrics_parallel", "calculate_gma",
    "calculate_gma_k",
    "calculate_maei", "calculate_mbv", "calculate_mbts", "calculate_mchi",
    "calculate_mpd", "calculate_mpu", "calculate_p_gma", "calculate_p_gmcsi",
    "calculate_p_mbts", "calculate_p_mpd",
    "calculate_p_mpu", "check_device", "check_ram_guard", "connect_data", "corridor_ratio",
    "compare", "cumulative_exposure", "excess_exposure", "guide", "interpret", "list_formulas",
    "matrix_multiply", "plot_analysis", "quickstart", "risk_acceleration", "risk_velocity",
    "report", "sample_data", "shortfall_exposure", "to_excel", "to_pdf",
]
