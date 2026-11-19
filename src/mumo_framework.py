"""Statistical boundary and risk-corridor calculations for the Mumo framework.

Based on the original Mumo Mathematical Framework created by Mumo Framework Authors (Root Project).
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import html
import heapq
import importlib
import json
import math
import platform
import statistics
from collections.abc import Sized
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, SupportsFloat, Tuple, cast

__version__ = "1.1.1"

_HEAP_THRESHOLD = 2048


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, (bool, str, bytes)):
        raise TypeError("{} must be a real number".format(name))
    try:
        result = float(cast(SupportsFloat, value))
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError("{} must be a real number".format(name)) from exc
    if not math.isfinite(result):
        raise ValueError("{} must be finite".format(name))
    return result


def _validated_data(data: Iterable[float]) -> List[float]:
    if isinstance(data, (str, bytes)):
        raise TypeError("data must be an iterable of numbers")
    try:
        iterator = iter(data)
    except TypeError as exc:
        raise TypeError("data must be an iterable of numbers") from exc
    values = [_finite_float(value, "data value") for value in iterator]
    if len(values) < 2:
        raise ValueError("data must contain at least two values")
    return values


def _ordered_data(data: Iterable[float]) -> List[float]:
    return sorted(_validated_data(data))


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("{} must be an integer".format(name))
    if value <= 0:
        raise ValueError("{} must be greater than zero".format(name))
    return value


def _slice_size(k: int, n: int) -> int:
    value = _positive_integer(k, "k")
    if value >= n:
        raise ValueError("k must be smaller than the number of data values")
    return value


def _weight(value: float, name: str) -> float:
    result = _finite_float(value, name)
    if not 0.0 <= result <= 1.0:
        raise ValueError("{} must be between 0 and 1".format(name))
    return result


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values)


class _AccurateSum:
    """Maintain a high-accuracy sum without retaining streamed values."""

    def __init__(self) -> None:
        self._partials: List[float] = []

    def add(self, value: float) -> None:
        partials = self._partials
        index = 0
        for partial in partials:
            if abs(value) < abs(partial):
                value, partial = partial, value
            high = value + partial
            low = partial - (high - value)
            if low:
                partials[index] = low
                index += 1
            value = high
        partials[index:] = [value]

    def total(self) -> float:
        return math.fsum(self._partials)


def _parametric_boundary_means(
    data: Iterable[float], k: int, fast: bool = False
) -> Tuple[float, float, float, float]:
    """Return top, top remainder, bottom, and bottom remainder means."""
    if isinstance(data, (str, bytes)):
        raise TypeError("data must be an iterable of numbers")
    if not isinstance(fast, bool):
        raise TypeError("fast must be a boolean")
    if fast:
        return _fast_parametric_boundary_means(data, k)
    if isinstance(data, Sized) and len(data) <= _HEAP_THRESHOLD:
        values = _ordered_data(data)
        size = _slice_size(k, len(values))
        return (
            _mean(values[-size:]),
            _mean(values[:-size]),
            _mean(values[:size]),
            _mean(values[size:]),
        )

    size = _positive_integer(k, "k")
    upper: List[float] = []
    lower: List[float] = []
    total = _AccurateSum()
    count = 0
    try:
        iterator = iter(data)
    except TypeError as exc:
        raise TypeError("data must be an iterable of numbers") from exc
    for raw_value in iterator:
        value = _finite_float(raw_value, "data value")
        count += 1
        total.add(value)
        if len(upper) < size:
            heapq.heappush(upper, value)
        elif value > upper[0]:
            heapq.heapreplace(upper, value)
        if len(lower) < size:
            heapq.heappush(lower, -value)
        elif value < -lower[0]:
            heapq.heapreplace(lower, -value)

    if count < 2:
        raise ValueError("data must contain at least two values")
    size = _slice_size(size, count)
    upper_mean = math.fsum(upper) / size
    lower_mean = -math.fsum(lower) / size
    total_value = total.total()
    upper_remainder = (total_value - math.fsum(upper)) / (count - size)
    lower_remainder = (total_value + math.fsum(lower)) / (count - size)
    return upper_mean, upper_remainder, lower_mean, lower_remainder


def _population_std_welford(values: Iterable[float]) -> float:
    count = 0
    mean = 0.0
    squared_deviation = 0.0
    for value in values:
        count += 1
        delta = value - mean
        mean += delta / count
        squared_deviation += delta * (value - mean)
    if count == 0:
        raise ValueError("at least one value is required")
    return math.sqrt(max(0.0, squared_deviation / count))


def _fast_parametric_boundary_means(
    data: Iterable[float], k: int
) -> Tuple[float, float, float, float]:
    try:
        numpy = importlib.import_module("numpy")
    except ImportError as exc:
        raise ImportError(
            'Fast calculations require the optional extra: pip install "mumo-engine[fast]"'
        ) from exc
    values = numpy.asarray(
        [_finite_float(value, "data value") for value in data], dtype=numpy.float64
    )
    if values.ndim != 1:
        raise ValueError("fast calculations require a one-dimensional dataset")
    if values.size < 2 or not numpy.isfinite(values).all():
        raise ValueError("data must contain at least two finite values")
    size = _slice_size(k, int(values.size))
    try:
        numba = importlib.import_module("numba")
    except ImportError:
        numba = None
    if numba is not None:
        @numba.njit
        def summarize(array, boundary_size):
            ordered = array.copy()
            ordered.sort()
            count = ordered.size
            upper = 0.0
            upper_error = 0.0
            upper_rest = 0.0
            upper_rest_error = 0.0
            lower = 0.0
            lower_error = 0.0
            lower_rest = 0.0
            lower_rest_error = 0.0
            for index in range(count):
                if index >= count - boundary_size:
                    adjusted = ordered[index] - upper_error
                    updated = upper + adjusted
                    upper_error = (updated - upper) - adjusted
                    upper = updated
                else:
                    adjusted = ordered[index] - upper_rest_error
                    updated = upper_rest + adjusted
                    upper_rest_error = (updated - upper_rest) - adjusted
                    upper_rest = updated
                if index < boundary_size:
                    adjusted = ordered[index] - lower_error
                    updated = lower + adjusted
                    lower_error = (updated - lower) - adjusted
                    lower = updated
                else:
                    adjusted = ordered[index] - lower_rest_error
                    updated = lower_rest + adjusted
                    lower_rest_error = (updated - lower_rest) - adjusted
                    lower_rest = updated
            return (
                upper / boundary_size,
                upper_rest / (count - boundary_size),
                lower / boundary_size,
                lower_rest / (count - boundary_size),
            )

        return tuple(float(value) for value in summarize(values, size))  # type: ignore[return-value]

    partitioned = numpy.partition(values, (size, int(values.size) - size))
    count = int(values.size)
    upper_sum = float(numpy.sum(partitioned[count - size :], dtype=numpy.float64))
    lower_sum = float(numpy.sum(partitioned[:size], dtype=numpy.float64))
    total = math.fsum(float(value) for value in values)
    return (
        upper_sum / size,
        (total - upper_sum) / (count - size),
        lower_sum / size,
        (total - lower_sum) / (count - size),
    )


def _chunk_summary(
    data: Iterable[float], k: int
) -> Tuple[int, float, List[float], List[float]]:
    upper: List[float] = []
    lower: List[float] = []
    total = _AccurateSum()
    count = 0
    for raw_value in data:
        value = _finite_float(raw_value, "data value")
        count += 1
        total.add(value)
        if len(upper) < k:
            heapq.heappush(upper, value)
        elif value > upper[0]:
            heapq.heapreplace(upper, value)
        if len(lower) < k:
            heapq.heappush(lower, -value)
        elif value < -lower[0]:
            heapq.heapreplace(lower, -value)
    return count, total.total(), upper, lower


def calculate_boundary_metrics_parallel(
    chunks: Iterable[Iterable[float]],
    k: int,
    alpha: float = 0.5,
    workers: Optional[int] = None,
) -> Dict[str, float]:
    """Calculate P-MPU, P-MPD, and MBV while merging bounded chunk summaries."""
    size = _positive_integer(k, "k")
    weight = _weight(alpha, "alpha")
    worker_count = 4 if workers is None else workers
    _positive_integer(worker_count, "workers")
    total = _AccurateSum()
    count = 0
    upper: List[float] = []
    lower: List[float] = []

    def merge(summary: Tuple[int, float, List[float], List[float]]) -> None:
        nonlocal count
        chunk_count, chunk_total, chunk_upper, chunk_lower = summary
        count += chunk_count
        total.add(chunk_total)
        for value in chunk_upper:
            if len(upper) < size:
                heapq.heappush(upper, value)
            elif value > upper[0]:
                heapq.heapreplace(upper, value)
        for negated in chunk_lower:
            if len(lower) < size:
                heapq.heappush(lower, negated)
            elif negated > lower[0]:
                heapq.heapreplace(lower, negated)

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        pending = set()
        for chunk in chunks:
            pending.add(executor.submit(_chunk_summary, chunk, size))
            if len(pending) >= worker_count * 2:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    merge(future.result())
        for future in pending:
            merge(future.result())

    if count < 2:
        raise ValueError("data must contain at least two values")
    _slice_size(size, count)
    total_value = total.total()
    upper_sum = math.fsum(upper)
    lower_sum = math.fsum(lower)
    p_mpu = weight * (upper_sum / size) + (1.0 - weight) * (
        (total_value - upper_sum) / (count - size)
    )
    p_mpd = weight * (-lower_sum / size) + (1.0 - weight) * (
        (total_value + lower_sum) / (count - size)
    )
    return {"P-MPU": p_mpu, "P-MPD": p_mpd, "MBV": p_mpu - p_mpd}


def calculate_mbts(data: Iterable[float]) -> float:
    """Return MBTS using the edge range and the mean of interior values."""
    values = _ordered_data(data)
    if len(values) < 3:
        raise ValueError("MBTS requires at least three data values")
    rest_mean = _mean(values[1:-1])
    return ((values[-1] - values[0]) / 2.0 + rest_mean) / 2.0


def calculate_gma_k(data: Iterable[float], k: int) -> float:
    """Return the non-parametric generalized average for boundary slices."""
    values = _ordered_data(data)
    size = _slice_size(k, len(values))
    return (
        _mean(values[-size:])
        + _mean(values[:-size])
        + _mean(values[:size])
        + _mean(values[size:])
    ) / 4.0


def calculate_p_mpu(
    data: Iterable[float], k: int, alpha: float = 0.5, fast: bool = False
) -> float:
    """Return parametric upside, weighting the top-k slice by alpha."""
    weight = _weight(alpha, "alpha")
    top_mean, remainder_mean, _, _ = _parametric_boundary_means(data, k, fast)
    return weight * top_mean + (1.0 - weight) * remainder_mean


def calculate_p_mpd(
    data: Iterable[float], k: int, alpha: float = 0.5, fast: bool = False
) -> float:
    """Return parametric downside, weighting the bottom-k slice by alpha."""
    weight = _weight(alpha, "alpha")
    _, _, bottom_mean, remainder_mean = _parametric_boundary_means(data, k, fast)
    return weight * bottom_mean + (1.0 - weight) * remainder_mean


def calculate_p_gma(
    data: Iterable[float],
    k: int,
    alpha: float = 0.5,
    beta: float = 0.5,
    fast: bool = False,
) -> float:
    """Blend parametric upside and downside using beta."""
    balance = _weight(beta, "beta")
    weight = _weight(alpha, "alpha")
    top_mean, top_remainder, bottom_mean, bottom_remainder = (
        _parametric_boundary_means(data, k, fast)
    )
    upside = weight * top_mean + (1.0 - weight) * top_remainder
    downside = weight * bottom_mean + (1.0 - weight) * bottom_remainder
    return balance * upside + (1.0 - balance) * downside


def calculate_mbv(
    data: Iterable[float], k: int, alpha: float = 0.5, fast: bool = False
) -> float:
    """Return MBV, the unit-preserving width between parametric boundaries."""
    weight = _weight(alpha, "alpha")
    top_mean, top_remainder, bottom_mean, bottom_remainder = (
        _parametric_boundary_means(data, k, fast)
    )
    return weight * (top_mean - bottom_mean) + (1.0 - weight) * (
        top_remainder - bottom_remainder
    )


def calculate_p_mbts(
    data: Iterable[float], k: int, alpha: float = 0.5
) -> float:
    """Return parametric MBTS using edge slices and the remaining-data mean.

    The supplied formula's ``mu_rest_core`` is interpreted as the mean of
    values left after removing the bottom-k and top-k boundary slices.
    """
    values = _ordered_data(data)
    size = _slice_size(k, len(values))
    if 2 * size >= len(values):
        raise ValueError("P-MBTS requires at least one value outside both k-slices")
    weight = _weight(alpha, "alpha")
    upper_mean = _mean(values[-size:])
    lower_mean = _mean(values[:size])
    rest_core_mean = _mean(values[size:-size])
    return ((upper_mean - lower_mean) / 2.0 + weight * rest_core_mean) / 2.0


def calculate_p_gmcsi(
    data: Iterable[float], k: int, alpha: float = 0.5
) -> float:
    """Return P-GMCSI using the centered k-value core cluster.

    Values are sorted first. The core is the contiguous slice starting at
    ``floor((n - k) / 2)``; the remainder contains every value outside it.
    For fractional sizing, obtain ``k`` from
    ``autotune_parameters(data, fraction=p).k``.
    """
    values = _ordered_data(data)
    size = _slice_size(k, len(values))
    weight = _weight(alpha, "alpha")
    start = (len(values) - size) // 2
    core = values[start : start + size]
    remainder = values[:start] + values[start + size :]
    return weight * _mean(core) + (1.0 - weight) * _mean(remainder)


def calculate_maei(
    data: Iterable[float],
    k: int,
    alpha: float = 0.5,
    beta: float = 0.5,
    gamma: float = 0.5,
) -> float:
    """Blend the generalized average and core-squeeze index using gamma."""
    values = _ordered_data(data)
    balance = _weight(gamma, "gamma")
    generalized = calculate_p_gma(values, k, alpha, beta)
    core = calculate_p_gmcsi(values, k, alpha)
    return balance * generalized + (1.0 - balance) * core


def calculate_mchi(
    data: Iterable[float],
    k: int,
    alpha: float = 0.5,
    gamma: float = 0.5,
) -> float:
    """Blend parametric MBTS and the core-squeeze index using gamma."""
    values = _ordered_data(data)
    balance = _weight(gamma, "gamma")
    tension = calculate_p_mbts(values, k, alpha)
    core = calculate_p_gmcsi(values, k, alpha)
    return balance * tension + (1.0 - balance) * core


@dataclass(frozen=True)
class MumoParameters:
    """Autotuned parameters for a dataset."""

    k: int
    alpha: float
    beta: float
    gamma: float = 0.5


@dataclass(frozen=True)
class MumoAnalysis:
    """Formula results, optional standard metrics, and comparison alerts."""

    metrics: Dict[str, float]
    standard_metrics: Optional[Dict[str, float]]
    blind_spot_alerts: Tuple[str, ...]
    k: int
    alpha: float
    beta: float
    gamma: float
    routing: str
    diagnostics: Dict[str, object] = field(default_factory=dict)
    explanations: Dict[str, str] = field(default_factory=dict)
    audit_stamp: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-compatible analysis result."""
        return {
            "metrics": dict(self.metrics),
            "standard_metrics": (
                None if self.standard_metrics is None else dict(self.standard_metrics)
            ),
            "blind_spot_alerts": list(self.blind_spot_alerts),
            "parameters": {
                "k": self.k,
                "alpha": self.alpha,
                "beta": self.beta,
                "gamma": self.gamma,
            },
            "routing": self.routing,
            "diagnostics": self.diagnostics,
            "explanations": dict(self.explanations),
            "audit_stamp": dict(self.audit_stamp),
        }

    def to_json(self, indent: Optional[int] = 2) -> str:
        """Serialize this analysis as JSON."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def executive_summary(self) -> str:
        """Create a concise decision-support summary with a traffic-light badge."""
        corridor = self.diagnostics.get("MI_vs_MBV", {})
        spreads = self.diagnostics.get("core_spreads", {})
        if self.blind_spot_alerts:
            badge = "[RED]"
            finding = "Blind-Spot Alerts require review."
        elif (
            isinstance(corridor, dict)
            and corridor.get("comparison") == "MBV > MI"
        ) or (isinstance(spreads, dict) and spreads.get("dominant_side") != "balanced"):
            badge = "[AMBER]"
            finding = "Review the corridor width and asymmetric core spreads."
        else:
            badge = "[GREEN]"
            finding = "No configured Blind-Spot Alert or dominant spread was detected."
        comparison = (
            corridor.get("comparison", "unavailable")
            if isinstance(corridor, dict)
            else "unavailable"
        )
        dominant = (
            spreads.get("dominant_side", "unavailable")
            if isinstance(spreads, dict)
            else "unavailable"
        )
        return (
            "{} Mumo executive summary\n{}\n"
            "MI vs. MBV: {}; core-spread dominance: {}.\n"
            "Exact analysis used {} observations (k={}, alpha={:.4g})."
        ).format(
            badge,
            finding,
            comparison,
            dominant,
            self.audit_stamp.get("row_count", "unknown"),
            self.k,
            self.alpha,
        )

    def to_html_report(self, path: str = "report.html") -> str:
        """Write an executive HTML report and return its path."""
        metrics = "".join(
            "<tr><th>{}</th><td>{:.10g}</td></tr>".format(
                html.escape(name), value
            )
            for name, value in self.metrics.items()
        )
        alerts = (
            "".join("<li>{}</li>".format(html.escape(item)) for item in self.blind_spot_alerts)
            if self.blind_spot_alerts
            else "<li>No Blind-Spot Alerts were triggered.</li>"
        )
        corridor = self.diagnostics.get("MI_vs_MBV", {})
        spreads = self.diagnostics.get("core_spreads", {})
        traffic = self.executive_summary().split(" ", 1)[0]
        content = """<!doctype html>
<html lang="en"><meta charset="utf-8"><title>Mumo Executive Report</title>
<style>body{{font:16px system-ui;margin:2rem;color:#172033}}.badge{{font-weight:bold;padding:.3rem .6rem;border-radius:.4rem;background:#eef2f8}}.cards{{display:flex;gap:1rem;flex-wrap:wrap}}.card{{border:1px solid #ccd4e0;border-radius:.5rem;padding:1rem;min-width:16rem}}table{{border-collapse:collapse}}td,th{{padding:.4rem .8rem;border-bottom:1px solid #ddd;text-align:left}}</style>
<h1>Mumo Executive Report</h1><p class="badge">{badge}</p>
<p>{summary}</p><div class="cards">
<section class="card"><h2>MI vs. MBV</h2><p>{corridor}</p></section>
<section class="card"><h2>Core-relative spreads</h2><p>{spreads}</p></section>
<section class="card"><h2>Blind-Spot check</h2><ul>{alerts}</ul></section></div>
<h2>Metrics</h2><table>{metrics}</table>
<h2>Audit reproducibility stamp</h2><pre>{audit}</pre></html>""".format(
            badge=html.escape(traffic),
            summary=html.escape(self.executive_summary()),
            corridor=html.escape(json.dumps(corridor, sort_keys=True)),
            spreads=html.escape(json.dumps(spreads, sort_keys=True)),
            alerts=alerts,
            metrics=metrics,
            audit=html.escape(json.dumps(self.audit_stamp, indent=2, sort_keys=True)),
        )
        with open(path, "w", encoding="utf-8") as report:
            report.write(content)
        return path


def autotune_parameters(
    data: Iterable[float],
    fraction: float = 0.05,
    mbv_baseline: Optional[float] = None,
    gamma: float = 0.5,
) -> MumoParameters:
    """Derive bounded k, alpha, and beta values from a dataset.

    The boundary/core size is ``floor(fraction * n)``, clamped to
    ``[1, n - 1]`` so both the selected slice and its remainder are nonempty.
    The specification's alpha and beta ratios are clamped to [0, 1]. If no
    MBV baseline is supplied, the observed data range is used. Constant data
    receives neutral alpha/beta settings where the corresponding ratio is
    undefined.

    When the returned ``k`` will also be used for P-MBTS, MAEI, or MCHI, it
    must additionally satisfy ``2 * k < n``; choose a fraction below 0.5
    for the usual fractional-sizing workflow.
    """
    values = _ordered_data(data)
    proportion = _finite_float(fraction, "fraction")
    if not 0.0 < proportion <= 1.0:
        raise ValueError("fraction must be greater than 0 and at most 1")
    balance = _weight(gamma, "gamma")

    size = min(len(values) - 1, max(1, math.floor(proportion * len(values))))
    span = values[-1] - values[0]
    average = _mean(values)
    if span == 0.0:
        alpha = 0.0
    elif average == 0.0:
        alpha = 1.0
    else:
        alpha = min(1.0, max(0.0, span / abs(average)))

    baseline = span if mbv_baseline is None else _finite_float(
        mbv_baseline, "mbv_baseline"
    )
    if baseline < 0.0:
        raise ValueError("mbv_baseline must not be negative")
    if baseline == 0.0:
        if span != 0.0:
            raise ValueError("mbv_baseline must be non-zero for non-constant data")
        beta = 0.5
    else:
        beta = min(1.0, max(0.0, (values[-1] - average) / baseline))
    return MumoParameters(k=size, alpha=alpha, beta=beta, gamma=balance)


def analyze_dataset(
    data: Iterable[float],
    k: Optional[int] = None,
    alpha: Optional[float] = None,
    beta: Optional[float] = None,
    gamma: Optional[float] = None,
    fraction: float = 0.05,
    compare_standard: bool = False,
    alert_tolerance: float = 0.1,
    explain: bool = False,
) -> MumoAnalysis:
    """Calculate Mumo formulas and optionally compare standard metrics.

    Explicit ``k`` and weights override autotuning. Parametric boundary means
    use heaps for large datasets and unsized iterables; small sized datasets
    use a sorted-boundary calculation. The alert tolerance is a fraction of
    the data range.
    """
    values = _validated_data(data)
    if len(values) < 3:
        raise ValueError("analysis requires at least three data values")
    if not isinstance(compare_standard, bool):
        raise TypeError("compare_standard must be a boolean")
    if not isinstance(explain, bool):
        raise TypeError("explain must be a boolean")
    tolerance = _weight(alert_tolerance, "alert_tolerance")

    tuned = autotune_parameters(values, fraction=fraction)
    size = (
        min(tuned.k, (len(values) - 1) // 2)
        if k is None
        else _slice_size(k, len(values))
    )
    if 2 * size >= len(values):
        raise ValueError("k must satisfy 2*k < the number of data values")
    weight = tuned.alpha if alpha is None else _weight(alpha, "alpha")
    balance = tuned.beta if beta is None else _weight(beta, "beta")
    equilibrium = tuned.gamma if gamma is None else _weight(gamma, "gamma")

    metrics = {
        "GMA-k": calculate_gma_k(values, size),
        "P-MPU": calculate_p_mpu(values, size, weight),
        "P-MPD": calculate_p_mpd(values, size, weight),
        "P-GMA": calculate_p_gma(values, size, weight, balance),
        "MBV": calculate_mbv(values, size, weight),
        "MBTS": calculate_mbts(values),
        "P-MBTS": calculate_p_mbts(values, size, weight),
        "P-GMCSI": calculate_p_gmcsi(values, size, weight),
        "MAEI": calculate_maei(values, size, weight, balance, equilibrium),
        "MCHI": calculate_mchi(values, size, weight, equilibrium),
    }
    core_truth = metrics["P-GMCSI"]
    upper_spread = metrics["P-MPU"] - core_truth
    lower_spread = core_truth - metrics["P-MPD"]
    corridor_width = metrics["MBV"]
    diagnostics: Dict[str, object] = {
        "MI": core_truth,
        "MI_vs_MBV": {
            "MI": core_truth,
            "MBV": corridor_width,
            "comparison": (
                "MBV > MI"
                if corridor_width > core_truth
                else "MI > MBV"
                if core_truth > corridor_width
                else "MI == MBV"
            ),
            "interpretation": (
                "The active risk corridor is wide relative to the index, indicating elevated dispersion, volatility, or tail spread."
                if corridor_width > core_truth
                else "The corridor is tight or compressed relative to the index, indicating a concentrated range or a high baseline relative to corridor width."
                if core_truth > corridor_width
                else "The index and corridor width are equal."
            ),
        },
        "core_spreads": {
            "MPU_minus_CSI": upper_spread,
            "CSI_minus_MPD": lower_spread,
            "dominant_side": (
                "upper"
                if upper_spread > lower_spread
                else "lower"
                if lower_spread > upper_spread
                else "balanced"
            ),
            "interpretation": (
                "Upper expansion dominates, indicating stronger upside skew above Core Truth."
                if upper_spread > lower_spread
                else "Lower exposure dominates, indicating heavier downside tail pull below Core Truth."
                if lower_spread > upper_spread
                else "Upper and lower core-relative spreads are balanced."
            ),
        },
    }
    metrics["MI"] = core_truth
    metrics["CSI"] = core_truth
    explanations = {
        "MI_vs_MBV": str(diagnostics["MI_vs_MBV"]["interpretation"]),  # type: ignore[index]
        "core_spreads": str(diagnostics["core_spreads"]["interpretation"]),  # type: ignore[index]
    } if explain else {}
    digest = hashlib.sha256(
        "\n".join(value.hex() for value in values).encode("ascii")
    ).hexdigest()

    standard_metrics: Optional[Dict[str, float]] = None
    alerts: Tuple[str, ...] = ()
    if compare_standard:
        standard_mean = _mean(values)
        standard_metrics = {
            "mean": standard_mean,
            "median": statistics.median(values),
            "standard_deviation": _population_std_welford(values),
        }
        scale = max(values) - min(values)
        references = (
            ("P-MPU", metrics["P-MPU"]),
            ("P-MPD", metrics["P-MPD"]),
            ("Core Truth (P-GMCSI)", metrics["P-GMCSI"]),
        )
        alerts = tuple(
            "Blind-Spot Alert: standard mean differs from {} by {:.6g} "
            "(>{:.0%} of data range).".format(
                name, abs(standard_mean - reference), tolerance
            )
            for name, reference in references
            if abs(standard_mean - reference) > tolerance * scale
        )

    return MumoAnalysis(
        metrics=metrics,
        standard_metrics=standard_metrics,
        blind_spot_alerts=alerts,
        k=size,
        alpha=weight,
        beta=balance,
        gamma=equilibrium,
        routing="heap" if len(values) > _HEAP_THRESHOLD else "sorted",
        diagnostics=diagnostics,
        explanations=explanations,
        audit_stamp={
            "engine_version": __version__,
            "python_version": platform.python_version(),
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "row_count": str(len(values)),
            "data_sha256": digest,
        },
    )


def analyze_all(
    data: Iterable[float],
    k: Optional[int] = None,
    alpha: Optional[float] = None,
    beta: Optional[float] = None,
    gamma: Optional[float] = None,
    fraction: float = 0.05,
    compare_standard: bool = False,
    alert_tolerance: float = 0.1,
) -> MumoAnalysis:
    """Calculate all active formulas and include explanatory diagnostics."""
    return analyze_dataset(
        data,
        k=k,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        fraction=fraction,
        compare_standard=compare_standard,
        alert_tolerance=alert_tolerance,
        explain=True,
    )


def _time_values(times: Optional[Sequence[float]], count: int) -> List[float]:
    if times is None:
        return [float(index) for index in range(count)]
    if len(times) != count:
        raise ValueError("times and values must have the same length")
    result = [_finite_float(value, "time") for value in times]
    if any(right <= left for left, right in zip(result, result[1:])):
        raise ValueError("times must be strictly increasing")
    return result


def risk_velocity(
    mbv_values: Iterable[float], times: Optional[Sequence[float]] = None
) -> List[float]:
    """Return interval risk velocities (first differences of MBV over time)."""
    values = [_finite_float(value, "MBV value") for value in mbv_values]
    if len(values) < 2:
        raise ValueError("at least two MBV values are required")
    time_values = _time_values(times, len(values))
    return [
        (right_value - left_value) / (right_time - left_time)
        for left_value, right_value, left_time, right_time in zip(
            values, values[1:], time_values, time_values[1:]
        )
    ]


def risk_acceleration(
    mbv_values: Iterable[float], times: Optional[Sequence[float]] = None
) -> List[float]:
    """Return acceleration estimates between adjacent risk-velocity intervals."""
    values = [_finite_float(value, "MBV value") for value in mbv_values]
    if len(values) < 3:
        raise ValueError("at least three MBV values are required")
    time_values = _time_values(times, len(values))
    velocity = risk_velocity(values, time_values)
    midpoints = [
        (left + right) / 2.0 for left, right in zip(time_values, time_values[1:])
    ]
    return [
        (right_velocity - left_velocity) / (right_time - left_time)
        for left_velocity, right_velocity, left_time, right_time in zip(
            velocity, velocity[1:], midpoints, midpoints[1:]
        )
    ]


def cumulative_exposure(
    floor_values: Iterable[float],
    observations: Iterable[float],
    times: Optional[Sequence[float]] = None,
) -> float:
    """Integrate floor minus observed values with the trapezoidal rule."""
    floors = [_finite_float(value, "floor value") for value in floor_values]
    spots = [_finite_float(value, "observation") for value in observations]
    if len(floors) != len(spots):
        raise ValueError("floor_values and observations must have the same length")
    if len(floors) < 2:
        raise ValueError("at least two points are required for integration")
    time_values = _time_values(times, len(floors))
    gaps = [floor - spot for floor, spot in zip(floors, spots)]
    return math.fsum(
        (left_gap + right_gap) * (right_time - left_time) / 2.0
        for left_gap, right_gap, left_time, right_time in zip(
            gaps, gaps[1:], time_values, time_values[1:]
        )
    )


def _matrix(values: Iterable[Iterable[float]], name: str) -> List[List[float]]:
    if isinstance(values, (str, bytes)):
        raise TypeError("{} must be a matrix".format(name))
    try:
        rows = [
            [_finite_float(value, "{} value".format(name)) for value in row]
            for row in values
        ]
    except TypeError as exc:
        raise TypeError("{} must be a matrix of numbers".format(name)) from exc
    if not rows or not rows[0]:
        raise ValueError("{} must not be empty".format(name))
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("{} must be rectangular".format(name))
    return rows


def boundary_matrix(
    data: Iterable[Iterable[float]], k: int, alpha: float = 0.5
) -> List[Tuple[float, float, float]]:
    """Calculate (P-MPU, P-MPD, MBV) for each row in a dataset matrix."""
    rows = _matrix(data, "data")
    return [
        (
            calculate_p_mpu(row, k, alpha),
            calculate_p_mpd(row, k, alpha),
            calculate_mbv(row, k, alpha),
        )
        for row in rows
    ]


def matrix_multiply(
    omega: Iterable[Iterable[float]], data: Iterable[Iterable[float]]
) -> List[List[float]]:
    """Multiply two compatible rectangular matrices (Y = Omega * X)."""
    left = _matrix(omega, "omega")
    right = _matrix(data, "data")
    if len(left[0]) != len(right):
        raise ValueError("omega columns must match data rows")
    columns = list(zip(*right))
    return [
        [math.fsum(a * b for a, b in zip(row, column)) for column in columns]
        for row in left
    ]


def _read_interactive_dataset() -> List[float]:
    print("Enter numbers separated by spaces or commas; use multiple lines.")
    print("Press Enter on a blank line when you have finished the dataset.")
    values: List[float] = []
    while True:
        line = input("data> ").strip()
        if not line:
            break
        try:
            line_values = [
                _finite_float(token, "data value")
                for token in line.replace(",", " ").split()
            ]
        except (TypeError, ValueError) as exc:
            print("Invalid data: {}. Please re-enter that line.".format(exc))
            continue
        values.extend(line_values)
    return values


def _read_interactive_float(prompt: str) -> float:
    while True:
        try:
            return _finite_float(input(prompt).strip(), prompt.strip())
        except (TypeError, ValueError) as exc:
            print("Invalid number: {}. Please try again.".format(exc))


def _read_interactive_int(prompt: str) -> int:
    while True:
        raw = input(prompt).strip()
        try:
            return int(raw)
        except ValueError:
            print("Please enter a whole number.")


def _read_interactive_k(count: int) -> int:
    maximum = (count - 1) // 2
    while True:
        value = _read_interactive_int(
            "Boundary/core size k (1 to {}): ".format(maximum)
        )
        if 1 <= value <= maximum:
            return value
        print("For these formulas, k must be at least 1 and 2*k must be < n.")


def _read_interactive_weight(name: str) -> float:
    while True:
        value = _read_interactive_float("{} (0 to 1): ".format(name))
        try:
            return _weight(value, name)
        except ValueError as exc:
            print("{} Please try again.".format(exc))


def main() -> int:
    """Run an interactive prompt for calculating Mumo formulas."""
    print("Mumo Framework interactive calculator")
    print("Enter as many data values as needed; available memory is the limit.")
    try:
        while True:
            try:
                data = _read_interactive_dataset()
                values = _ordered_data(data)
                if len(values) < 3:
                    raise ValueError("at least three data values are required")
                k = _read_interactive_k(len(values))
                alpha = _read_interactive_weight("alpha")
                beta = _read_interactive_weight("beta")
                gamma = _read_interactive_weight("gamma")
                compare_standard = (
                    input("Compare standard metrics? [y/N]: ").strip().lower()
                    in ("y", "yes")
                )
                analysis = analyze_dataset(
                    values, k, alpha, beta, gamma, compare_standard=compare_standard
                )
                print("\nResults ({} values):".format(len(values)))
                for name, result in analysis.metrics.items():
                    print("{:10s} {:.10g}".format(name + ":", result))
                if analysis.standard_metrics is not None:
                    print("\nStandard baseline metrics:")
                    for name, result in analysis.standard_metrics.items():
                        print("{:22s} {:.10g}".format(name + ":", result))
                    for alert in analysis.blind_spot_alerts:
                        print(alert)
                print(
                    "Baseline routing: {} (k={}, alpha={:.4g})".format(
                        analysis.routing, analysis.k, analysis.alpha
                    )
                )
                print("Autotuned:", autotune_parameters(values))
            except (TypeError, ValueError) as exc:
                print("Could not calculate results: {}".format(exc))

            again = input("\nCalculate another dataset? [y/N]: ").strip().lower()
            if again not in ("y", "yes"):
                return 0
    except (EOFError, KeyboardInterrupt):
        print("\nExiting Mumo calculator.")
        return 0


class MumoEngine:
    """Convenient namespace exposing the framework's calculations."""

    analyze_dataset = staticmethod(analyze_dataset)
    analyze_all = staticmethod(analyze_all)
    calculate_mbts = staticmethod(calculate_mbts)
    calculate_gma_k = staticmethod(calculate_gma_k)
    calculate_p_mpu = staticmethod(calculate_p_mpu)
    calculate_p_mpd = staticmethod(calculate_p_mpd)
    calculate_p_gma = staticmethod(calculate_p_gma)
    calculate_mbv = staticmethod(calculate_mbv)
    calculate_boundary_metrics_parallel = staticmethod(calculate_boundary_metrics_parallel)
    calculate_p_mbts = staticmethod(calculate_p_mbts)
    calculate_p_gmcsi = staticmethod(calculate_p_gmcsi)
    calculate_maei = staticmethod(calculate_maei)
    calculate_mchi = staticmethod(calculate_mchi)
    autotune_parameters = staticmethod(autotune_parameters)
    risk_velocity = staticmethod(risk_velocity)
    risk_acceleration = staticmethod(risk_acceleration)
    cumulative_exposure = staticmethod(cumulative_exposure)
    boundary_matrix = staticmethod(boundary_matrix)
    matrix_multiply = staticmethod(matrix_multiply)


__all__ = [
    "MumoAnalysis",
    "MumoEngine",
    "MumoParameters",
    "__version__",
    "analyze_dataset",
    "analyze_all",
    "autotune_parameters",
    "boundary_matrix",
    "calculate_gma_k",
    "calculate_maei",
    "calculate_mbv",
    "calculate_boundary_metrics_parallel",
    "calculate_mbts",
    "calculate_mchi",
    "calculate_p_gma",
    "calculate_p_gmcsi",
    "calculate_p_mbts",
    "calculate_p_mpd",
    "calculate_p_mpu",
    "cumulative_exposure",
    "matrix_multiply",
    "risk_acceleration",
    "risk_velocity",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
