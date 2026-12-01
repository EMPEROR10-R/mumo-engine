"""Dependency-free statistical boundary calculations for mumo-engine 1.2.0.

The public formulas use the notation defined in the package specification:
sorted data ``x(1) <= ... <= x(n)``, top/bottom slice size ``k``, mean ``mu``,
top mean ``T+``, bottom mean ``T-``, remainder means ``R+`` and ``R-``, and
tail span ``D = T+ - T-``.
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from collections import deque
from collections.abc import Iterable, Iterator, Sized
from dataclasses import dataclass, field
from datetime import datetime, timezone
import bisect
import hashlib
import heapq
import html
import importlib
import json
import math
import platform
import statistics
import warnings
from typing import Dict, Iterable as TypingIterable, List, Optional, Sequence, SupportsFloat, Tuple, cast

__version__ = "1.2.0"

_HEAP_THRESHOLD = 2048
ASYMMETRY_AMBER_THRESHOLD = 0.2
ALERT_RANGE_TOLERANCE = 0.1


class CorridorInversionWarning(UserWarning):
    """Warning emitted when MBV is below the admissible corridor floor."""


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
    if not values:
        raise ValueError("cannot calculate a mean of no values")
    return math.fsum(values) / len(values)


class _AccurateSum:
    """Maintain a high-accuracy running sum using Shewchuk-style partials."""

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


@dataclass(frozen=True)
class _SortedData:
    """Immutable sorted view of a validated in-memory dataset."""

    values: Tuple[float, ...]
    n: int = field(init=False)
    mu: float = field(init=False)
    minimum: float = field(init=False)
    maximum: float = field(init=False)

    def __init__(self, data: TypingIterable[float]) -> None:
        if isinstance(data, (str, bytes)):
            raise TypeError("data must be an iterable of numbers")
        if isinstance(data, _SortedData):
            object.__setattr__(self, "values", data.values)
        else:
            try:
                values = [_finite_float(value, "data value") for value in iter(data)]
            except TypeError as exc:
                raise TypeError("data must be an iterable of numbers") from exc
            if len(values) < 2:
                raise ValueError("data must contain at least two values")
            object.__setattr__(self, "values", tuple(sorted(values)))
        n = len(self.values)
        if n < 2:
            raise ValueError("data must contain at least two values")
        object.__setattr__(self, "n", n)
        object.__setattr__(self, "mu", math.fsum(self.values) / n)
        object.__setattr__(self, "minimum", self.values[0])
        object.__setattr__(self, "maximum", self.values[-1])

    def top_mean(self, k: int) -> float:
        size = _slice_size(k, self.n)
        return math.fsum(self.values[-size:]) / size

    def bottom_mean(self, k: int) -> float:
        size = _slice_size(k, self.n)
        return math.fsum(self.values[:size]) / size

    def rest_below(self, k: int) -> float:
        size = _slice_size(k, self.n)
        return math.fsum(self.values[:-size]) / (self.n - size)

    def rest_above(self, k: int) -> float:
        size = _slice_size(k, self.n)
        return math.fsum(self.values[size:]) / (self.n - size)

    def core_mean(self, k: int) -> float:
        size = _slice_size(k, self.n)
        start = (self.n - size) // 2
        return math.fsum(self.values[start:start + size]) / size

    def tail_rest_mean(self, k: int) -> float:
        size = _slice_size(k, self.n)
        if 2 * size >= self.n:
            raise ValueError("P-MBTS requires at least one value outside both k-slices")
        return math.fsum(self.values[size:-size]) / (self.n - 2 * size)


def _as_sorted(data: TypingIterable[float]) -> _SortedData:
    return data if isinstance(data, _SortedData) else _SortedData(data)


def _validated_data(data: TypingIterable[float]) -> List[float]:
    """Backward-compatible dependency-free validation helper."""
    return list(_SortedData(data).values)


def _ordered_data(data: TypingIterable[float]) -> List[float]:
    return list(_SortedData(data).values)


def _population_std_welford(values: TypingIterable[float]) -> float:
    count = 0
    mean = 0.0
    squared_deviation = 0.0
    for raw in values:
        value = _finite_float(raw, "standard metric value")
        count += 1
        delta = value - mean
        mean += delta / count
        squared_deviation += delta * (value - mean)
    if count == 0:
        raise ValueError("at least one value is required")
    return math.sqrt(max(0.0, squared_deviation / count))


_NUMBA_SUMMARIZER = None


def _get_numba_summarizer() -> object:
    """Create the Numba boundary summarizer once and reuse it."""
    global _NUMBA_SUMMARIZER
    if _NUMBA_SUMMARIZER is not None:
        return _NUMBA_SUMMARIZER
    try:
        numba = importlib.import_module("numba")
    except ImportError:
        return None

    @numba.njit(cache=True)
    def summarize(array, boundary_size):
        ordered = array.copy()
        ordered.sort()
        count = ordered.size
        upper = 0.0
        upper_rest = 0.0
        lower = 0.0
        lower_rest = 0.0
        for index in range(count):
            if index >= count - boundary_size:
                upper += ordered[index]
            else:
                upper_rest += ordered[index]
            if index < boundary_size:
                lower += ordered[index]
            else:
                lower_rest += ordered[index]
        return (
            upper / boundary_size,
            upper_rest / (count - boundary_size),
            lower / boundary_size,
            lower_rest / (count - boundary_size),
        )

    _NUMBA_SUMMARIZER = summarize
    return summarize


def _fast_boundaries(values: _SortedData, k: int) -> Tuple[float, float, float, float]:
    try:
        numpy = importlib.import_module("numpy")
    except ImportError as exc:
        raise ImportError(
            'Fast calculations require the optional extra: pip install "mumo-engine[fast]"'
        ) from exc
    array = numpy.asarray(list(values.values), dtype=numpy.float64)
    summarizer = _get_numba_summarizer()
    if summarizer is not None:
        return tuple(float(value) for value in summarizer(array, k))  # type: ignore[return-value]
    partitioned = numpy.partition(array, (k - 1, values.n - k))
    top = partitioned[values.n - k:]
    bottom = partitioned[:k]
    top_sum = math.fsum(float(value) for value in top)
    bottom_sum = math.fsum(float(value) for value in bottom)
    return (
        top_sum / k,
        math.fsum(float(value) for value in partitioned[:values.n - k]) / (values.n - k),
        bottom_sum / k,
        math.fsum(float(value) for value in partitioned[k:]) / (values.n - k),
    )


def _parametric_boundary_means(
    data: TypingIterable[float], k: int, fast: bool = False
) -> Tuple[float, float, float, float]:
    """Return T+, R+, T-, R- in that order."""
    if not isinstance(fast, bool):
        raise TypeError("fast must be a boolean")
    if isinstance(data, _SortedData):
        sd = data
        size = _slice_size(k, sd.n)
        if fast:
            return _fast_boundaries(sd, size)
        return (
            sd.top_mean(size),
            sd.rest_below(size),
            sd.bottom_mean(size),
            sd.rest_above(size),
        )
    if fast:
        sd = _SortedData(data)
        size = _slice_size(k, sd.n)
        return _fast_boundaries(sd, size)
    if isinstance(data, (str, bytes)):
        raise TypeError("data must be an iterable of numbers")
    if isinstance(data, Sized) and len(data) <= _HEAP_THRESHOLD:
        sd = _SortedData(data)
        size = _slice_size(k, sd.n)
        return sd.top_mean(size), sd.rest_below(size), sd.bottom_mean(size), sd.rest_above(size)

    size = _positive_integer(k, "k")
    upper: List[float] = []
    lower: List[float] = []
    rest_below = _AccurateSum()
    rest_above = _AccurateSum()
    rest_below_values: List[float] = []
    rest_above_values: List[float] = []
    count = 0
    try:
        iterator = iter(data)
    except TypeError as exc:
        raise TypeError("data must be an iterable of numbers") from exc
    for raw in iterator:
        value = _finite_float(raw, "data value")
        count += 1
        if len(upper) < size:
            heapq.heappush(upper, value)
        elif value > upper[0]:
            evicted = heapq.heapreplace(upper, value)
            rest_below.add(evicted)
            rest_below_values.append(evicted)
        else:
            rest_below.add(value)
            rest_below_values.append(value)
        if len(lower) < size:
            heapq.heappush(lower, -value)
        elif value < -lower[0]:
            evicted = heapq.heapreplace(lower, -value)
            rest_above.add(-evicted)
            rest_above_values.append(-evicted)
        else:
            rest_above.add(value)
            rest_above_values.append(value)
    if count < 2:
        raise ValueError("data must contain at least two values")
    size = _slice_size(size, count)
    # Values evicted when the heap was full must not also be in a heap remainder.
    upper_mean = math.fsum(upper) / size
    lower_mean = -math.fsum(lower) / size
    return (
        upper_mean,
        rest_below.total() / (count - size),
        lower_mean,
        rest_above.total() / (count - size),
    )


def _derive_parameters(
    sd: _SortedData,
    k: Optional[int] = None,
    fraction: float = 0.05,
    wide_fraction: float = 0.25,
) -> MumoParameters:
    proportion = _finite_float(fraction, "fraction")
    wide = _finite_float(wide_fraction, "wide_fraction")
    if not 0.0 < proportion < 0.5:
        raise ValueError("fraction must be greater than 0 and less than 0.5")
    if not 0.0 < wide <= 0.5:
        raise ValueError("wide_fraction must be greater than 0 and at most 0.5")
    derived_k = min((sd.n - 1) // 2, max(1, math.floor(proportion * sd.n)))
    size = derived_k if k is None else _slice_size(k, sd.n)
    q = min(sd.n // 2, max(2 * size, math.ceil(wide * sd.n)))
    dk = sd.top_mean(size) - sd.bottom_mean(size)
    dq = sd.top_mean(q) - sd.bottom_mean(q) if q > 0 else 0.0
    h = dq / dk if q > size and dk > 0.0 else 0.5
    h = min(1.0, max(0.0, h))
    alpha = size / sd.n + (1.0 - size / sd.n) * h
    tp = sd.top_mean(size)
    tm = sd.bottom_mean(size)
    beta = (tp - sd.mu) / (tp - tm) if tp != tm else 0.5
    beta = min(1.0, max(0.0, beta))
    return MumoParameters(k=size, alpha=alpha, beta=beta, gamma=h)


def alpha_floor(n: int, k: int) -> float:
    """Return k/n, the minimum admissible alpha for a corridor."""
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError("n must be an integer")
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer")
    if n < 2:
        raise ValueError("n must be at least 2")
    _slice_size(k, n)
    return k / n


def autotune_parameters(
    data: TypingIterable[float],
    fraction: float = 0.05,
    wide_fraction: float = 0.25,
    gamma: Optional[float] = None,
    mbv_baseline: Optional[float] = None,
) -> "MumoParameters":
    """Derive k, alpha, beta and gamma from D(m), tail fall-off and centering."""
    sd = _as_sorted(data)
    if mbv_baseline is not None:
        warnings.warn(
            "mbv_baseline is accepted only for backward compatibility and is ignored",
            DeprecationWarning,
            stacklevel=2,
        )
    if gamma is not None:
        supplied_gamma = _weight(gamma, "gamma")
    tuned = _derive_parameters(sd, None, fraction, wide_fraction)
    return MumoParameters(
        k=tuned.k,
        alpha=tuned.alpha,
        beta=tuned.beta,
        gamma=supplied_gamma if gamma is not None else tuned.gamma,
    )


def calculate_mbts(data: TypingIterable[float]) -> float:
    """Return MBTS = ((x(n)-x(1))/2 + mean(x(2..n-1)))/2."""
    sd = _as_sorted(data)
    if sd.n < 3:
        raise ValueError("MBTS requires at least three data values")
    interior = sd.values[1:-1]
    return ((sd.maximum - sd.minimum) / 2.0 + math.fsum(interior) / len(interior)) / 2.0


def calculate_gma_k(data: TypingIterable[float], k: Optional[int]) -> float:
    """Return GMA-k = (T+ + R+ + T- + R-)/4."""
    sd = _as_sorted(data)
    if k is None:
        size = autotune_parameters(sd).k
    else:
        size = _slice_size(k, sd.n)
    return (
        sd.top_mean(size) + sd.rest_below(size)
        + sd.bottom_mean(size) + sd.rest_above(size)
    ) / 4.0


def calculate_p_mpu(
    data: TypingIterable[float],
    k: Optional[int] = None,
    alpha: Optional[float] = None,
    fast: bool = False,
) -> float:
    """Return P-MPU = alpha*T+ + (1-alpha)*R+, the upper boundary."""
    sd = _as_sorted(data)
    if k is None:
        tuned = autotune_parameters(sd)
        size = tuned.k
        weight = tuned.alpha if alpha is None else _weight(alpha, "alpha")
    else:
        size = _slice_size(k, sd.n)
        weight = _derive_parameters(sd, size).alpha if alpha is None else _weight(alpha, "alpha")
    top, top_rest, _, _ = _parametric_boundary_means(sd, size, fast)
    return weight * top + (1.0 - weight) * top_rest


def calculate_p_mpd(
    data: TypingIterable[float],
    k: Optional[int] = None,
    alpha: Optional[float] = None,
    fast: bool = False,
) -> float:
    """Return P-MPD = alpha*T- + (1-alpha)*R-, the lower boundary."""
    sd = _as_sorted(data)
    if k is None:
        tuned = autotune_parameters(sd)
        size = tuned.k
        weight = tuned.alpha if alpha is None else _weight(alpha, "alpha")
    else:
        size = _slice_size(k, sd.n)
        weight = _derive_parameters(sd, size).alpha if alpha is None else _weight(alpha, "alpha")
    _, _, bottom, bottom_rest = _parametric_boundary_means(sd, size, fast)
    return weight * bottom + (1.0 - weight) * bottom_rest


def calculate_p_gma(
    data: TypingIterable[float],
    k: Optional[int] = None,
    alpha: Optional[float] = None,
    beta: Optional[float] = None,
    fast: bool = False,
) -> float:
    """Return P-GMA = beta*P-MPU + (1-beta)*P-MPD."""
    sd = _as_sorted(data)
    if k is None:
        tuned = autotune_parameters(sd)
        size = tuned.k
    else:
        size = _slice_size(k, sd.n)
        tuned = _derive_parameters(sd, size)
    weight = tuned.alpha if alpha is None else _weight(alpha, "alpha")
    balance = tuned.beta if beta is None else _weight(beta, "beta")
    top, top_rest, bottom, bottom_rest = _parametric_boundary_means(sd, size, fast)
    upper = weight * top + (1.0 - weight) * top_rest
    lower = weight * bottom + (1.0 - weight) * bottom_rest
    return balance * upper + (1.0 - balance) * lower


def calculate_mbv(
    data: TypingIterable[float],
    k: Optional[int] = None,
    alpha: Optional[float] = None,
    fast: bool = False,
    strict: bool = False,
) -> float:
    """Return signed MBV = P-MPU-P-MPD; warn or raise below alpha >= k/n."""
    sd = _as_sorted(data)
    if k is None:
        tuned = autotune_parameters(sd)
        size = tuned.k
        weight = tuned.alpha if alpha is None else _weight(alpha, "alpha")
    else:
        size = _slice_size(k, sd.n)
        weight = _derive_parameters(sd, size).alpha if alpha is None else _weight(alpha, "alpha")
    if not isinstance(strict, bool):
        raise TypeError("strict must be a boolean")
    if weight < alpha_floor(sd.n, size):
        message = "Inverted corridor: alpha is below k/n; MBV is negative."
        if strict:
            raise ValueError(message)
        warnings.warn(message, CorridorInversionWarning, stacklevel=2)
    top, top_rest, bottom, bottom_rest = _parametric_boundary_means(sd, size, fast)
    return (
        weight * (top - bottom)
        + (1.0 - weight) * (top_rest - bottom_rest)
    )


def calculate_p_mbts(
    data: TypingIterable[float],
    k: Optional[int] = None,
    alpha: Optional[float] = None,
    fast: bool = False,
) -> float:
    """Return P-MBTS = alpha*H + (1-alpha)*Q, with H=(T+-T-)/2."""
    sd = _as_sorted(data)
    if k is None:
        tuned = autotune_parameters(sd)
        size = tuned.k
        weight = tuned.alpha if alpha is None else _weight(alpha, "alpha")
    else:
        size = _slice_size(k, sd.n)
        weight = _derive_parameters(sd, size).alpha if alpha is None else _weight(alpha, "alpha")
    if not isinstance(fast, bool):
        raise TypeError("fast must be a boolean")
    if 2 * size >= sd.n:
        raise ValueError("P-MBTS requires at least one value outside both k-slices")
    h = (sd.top_mean(size) - sd.bottom_mean(size)) / 2.0
    q = math.fsum(sd.values[size:-size]) / (sd.n - 2 * size)
    return weight * h + (1.0 - weight) * q


def calculate_p_gmcsi(
    data: TypingIterable[float],
    k: Optional[int] = None,
    alpha: Optional[float] = None,
    fast: bool = False,
) -> float:
    """Return P-GMCSI = alpha*C+(1-alpha)*O using a symmetric odd-window core."""
    sd = _as_sorted(data)
    if k is None:
        tuned = autotune_parameters(sd)
        size = tuned.k
        weight = tuned.alpha if alpha is None else _weight(alpha, "alpha")
    else:
        size = _slice_size(k, sd.n)
        weight = _derive_parameters(sd, size).alpha if alpha is None else _weight(alpha, "alpha")
    if not isinstance(fast, bool):
        raise TypeError("fast must be a boolean")
    n = sd.n
    m = n - size
    if m % 2 == 0:
        start = m // 2
        core = sd.values[start:start + size]
        outside = sd.values[:start] + sd.values[start + size:]
        c_mean = math.fsum(core) / len(core)
        o_mean = math.fsum(outside) / len(outside)
    else:
        first = (m - 1) // 2
        second = (m + 1) // 2
        first_core = sd.values[first:first + size]
        second_core = sd.values[second:second + size]
        c_mean = (
            math.fsum(first_core) / len(first_core)
            + math.fsum(second_core) / len(second_core)
        ) / 2.0
        first_outside = sd.values[:first] + sd.values[first + size:]
        second_outside = sd.values[:second] + sd.values[second + size:]
        o_mean = (
            math.fsum(first_outside) / len(first_outside)
            + math.fsum(second_outside) / len(second_outside)
        ) / 2.0
    return weight * c_mean + (1.0 - weight) * o_mean


def calculate_maei(
    data: TypingIterable[float],
    k: Optional[int] = None,
    alpha: Optional[float] = None,
    beta: Optional[float] = None,
    gamma: Optional[float] = None,
    fast: bool = False,
) -> float:
    """Return MAEI = gamma*P-GMA+(1-gamma)*P-GMCSI."""
    sd = _as_sorted(data)
    if k is None:
        tuned = autotune_parameters(sd)
        size = tuned.k
    else:
        size = _slice_size(k, sd.n)
        tuned = _derive_parameters(sd, size)
    weight = tuned.alpha if alpha is None else _weight(alpha, "alpha")
    balance = tuned.beta if beta is None else _weight(beta, "beta")
    equilibrium = tuned.gamma if gamma is None else _weight(gamma, "gamma")
    gma = calculate_p_gma(sd, size, weight, balance, fast)
    core = calculate_p_gmcsi(sd, size, weight, fast)
    return equilibrium * gma + (1.0 - equilibrium) * core


def calculate_mchi(
    data: TypingIterable[float],
    k: Optional[int] = None,
    alpha: Optional[float] = None,
    gamma: Optional[float] = None,
    fast: bool = False,
) -> float:
    """Return MCHI = gamma*P-MBTS+(1-gamma)*P-GMCSI."""
    sd = _as_sorted(data)
    if k is None:
        tuned = autotune_parameters(sd)
        size = tuned.k
    else:
        size = _slice_size(k, sd.n)
        tuned = _derive_parameters(sd, size)
    weight = tuned.alpha if alpha is None else _weight(alpha, "alpha")
    equilibrium = tuned.gamma if gamma is None else _weight(gamma, "gamma")
    tension = calculate_p_mbts(sd, size, weight, fast)
    core = calculate_p_gmcsi(sd, size, weight, fast)
    return equilibrium * tension + (1.0 - equilibrium) * core


def corridor_ratio(
    data: TypingIterable[float],
    k: Optional[int] = None,
    alpha: Optional[float] = None,
) -> float:
    """Return MBV/range, or 0.0 when the observed range is zero."""
    sd = _as_sorted(data)
    size = autotune_parameters(sd).k if k is None else _slice_size(k, sd.n)
    weight = _derive_parameters(sd, size).alpha if alpha is None else _weight(alpha, "alpha")
    spread = sd.maximum - sd.minimum
    if spread == 0.0:
        return 0.0
    mbv = calculate_mbv(sd, size, weight)
    return mbv / spread


def asymmetry_index(
    data: TypingIterable[float],
    k: Optional[int] = None,
    alpha: Optional[float] = None,
    beta: Optional[float] = None,
    gamma: Optional[float] = None,
) -> float:
    """Return (P-MPU+P-MPD-2*P-GMCSI)/(2*range), or 0.0 for constant data."""
    sd = _as_sorted(data)
    size = autotune_parameters(sd).k if k is None else _slice_size(k, sd.n)
    tuned = _derive_parameters(sd, size)
    weight = tuned.alpha if alpha is None else _weight(alpha, "alpha")
    spread = sd.maximum - sd.minimum
    if spread == 0.0:
        return 0.0
    upper = calculate_p_mpu(sd, size, weight)
    lower = calculate_p_mpd(sd, size, weight)
    core = calculate_p_gmcsi(sd, size, weight)
    return (upper + lower - 2.0 * core) / (2.0 * spread)


@dataclass(frozen=True)
class MumoParameters:
    """Data-derived parameters k, alpha, beta and gamma."""

    k: int
    alpha: float
    beta: float
    gamma: float = 0.5


@dataclass(frozen=True)
class MumoAnalysis:
    """Formula results, optional standard metrics, alerts and diagnostics."""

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
        return {
            "metrics": dict(self.metrics),
            "standard_metrics": None if self.standard_metrics is None else dict(self.standard_metrics),
            "blind_spot_alerts": list(self.blind_spot_alerts),
            "parameters": {"k": self.k, "alpha": self.alpha, "beta": self.beta, "gamma": self.gamma},
            "routing": self.routing,
            "diagnostics": self.diagnostics,
            "explanations": dict(self.explanations),
            "audit_stamp": dict(self.audit_stamp),
        }

    def to_json(self, indent: Optional[int] = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def executive_summary(self) -> str:
        corridor = self.diagnostics.get("corridor", {})
        asymmetry = self.diagnostics.get("asymmetry", {})
        if self.blind_spot_alerts:
            badge, finding = "[RED]", "Blind-Spot Alerts require review."
        elif (
            isinstance(corridor, dict)
            and not bool(corridor.get("admissible", True))
        ) or (
            isinstance(asymmetry, dict)
            and abs(float(asymmetry.get("index", 0.0))) > ASYMMETRY_AMBER_THRESHOLD
        ):
            badge, finding = "[AMBER]", "Review the corridor or asymmetric core pull."
        else:
            badge, finding = "[GREEN]", "No configured Blind-Spot Alert or amber condition was detected."
        dominant = (
            asymmetry.get("dominant_side", "balanced")
            if isinstance(asymmetry, dict) else "balanced"
        )
        return "{} Mumo executive summary\n{}\nCorridor and asymmetry diagnostics: dominant side {}.\nExact analysis used {} observations (k={}, alpha={:.4g}).".format(
            badge, finding, dominant, self.audit_stamp.get("row_count", "unknown"), self.k, self.alpha
        )

    def to_html_report(self, path: str = "report.html") -> str:
        metrics = "".join(
            "<tr><th>{}</th><td>{:.10g}</td></tr>".format(html.escape(name), value)
            for name, value in self.metrics.items()
        )
        alerts = (
            "".join("<li>{}</li>".format(html.escape(item)) for item in self.blind_spot_alerts)
            if self.blind_spot_alerts
            else "<li>No Blind-Spot Alerts were triggered.</li>"
        )
        corridor = self.diagnostics.get("corridor", {})
        asymmetry = self.diagnostics.get("asymmetry", {})
        spreads = self.diagnostics.get("core_spreads", {})
        traffic = self.executive_summary().split(" ", 1)[0]
        warning = (
            "<p style='color:#b42318;font-weight:bold'>Warning: Inverted corridor: "
            "alpha is below k/n; MBV is negative.</p>"
            if not bool(corridor.get("admissible", True)) else ""
        )
        content = """<!doctype html>
<html lang="en"><meta charset="utf-8"><title>Mumo Executive Report</title>
<style>body{{font:16px system-ui;margin:2rem;color:#172033}}.badge{{font-weight:bold;padding:.3rem .6rem;border-radius:.4rem;background:#eef2f8}}.cards{{display:flex;gap:1rem;flex-wrap:wrap}}.card{{border:1px solid #ccd4e0;border-radius:.5rem;padding:1rem;min-width:16rem}}table{{border-collapse:collapse}}td,th{{padding:.4rem .8rem;border-bottom:1px solid #ddd;text-align:left}}</style>
<h1>Mumo Executive Report</h1><p class="badge">{badge}</p>{warning}
<p>{summary}</p><div class="cards">
<section class="card"><h2>Corridor Ratio</h2><p>{corridor}</p></section>
<section class="card"><h2>Asymmetry Index</h2><p>{asymmetry}</p></section>
<section class="card"><h2>Core-relative spreads</h2><p>{spreads}</p></section>
<section class="card"><h2>Blind-Spot check</h2><ul>{alerts}</ul></section></div>
<h2>Metrics</h2><table>{metrics}</table>
<h2>Deprecated MI vs. MBV</h2><p>{deprecated}</p>
<h2>Audit reproducibility stamp</h2><pre>{audit}</pre></html>""".format(
            badge=html.escape(traffic),
            warning=warning,
            summary=html.escape(self.executive_summary()),
            corridor=html.escape(json.dumps(corridor, sort_keys=True)),
            asymmetry=html.escape(json.dumps(asymmetry, sort_keys=True)),
            spreads=html.escape(json.dumps(spreads, sort_keys=True)),
            alerts=alerts,
            metrics=metrics,
            deprecated=html.escape(json.dumps(self.diagnostics.get("MI_vs_MBV", {}), sort_keys=True)),
            audit=html.escape(json.dumps(self.audit_stamp, indent=2, sort_keys=True)),
        )
        with open(path, "w", encoding="utf-8") as report:
            report.write(content)
        return path


def analyze_dataset(
    data: TypingIterable[float],
    k: Optional[int] = None,
    alpha: Optional[float] = None,
    beta: Optional[float] = None,
    gamma: Optional[float] = None,
    fraction: float = 0.05,
    compare_standard: bool = False,
    alert_tolerance: float = 0.1,
    explain: bool = False,
    fast: bool = False,
    strict: bool = False,
) -> MumoAnalysis:
    """Analyze a dataset exactly once, deriving omitted k/weights where possible."""
    if not isinstance(compare_standard, bool):
        raise TypeError("compare_standard must be a boolean")
    if not isinstance(explain, bool):
        raise TypeError("explain must be a boolean")
    if not isinstance(fast, bool):
        raise TypeError("fast must be a boolean")
    if not isinstance(strict, bool):
        raise TypeError("strict must be a boolean")
    tolerance = _weight(alert_tolerance, "alert_tolerance")
    sized = isinstance(data, Sized)
    sd = data if isinstance(data, _SortedData) else _SortedData(data)
    if sd.n < 3:
        raise ValueError("analysis requires at least three data values")
    tuned = _derive_parameters(sd, None, fraction, 0.25)
    size = tuned.k if k is None else _slice_size(k, sd.n)
    if 2 * size >= sd.n:
        raise ValueError("k must satisfy 2*k < the number of data values")
    supplied_k = k is not None
    if k is not None:
        tuned = _derive_parameters(sd, size, fraction, 0.25)
    weight = tuned.alpha if alpha is None else _weight(alpha, "alpha")
    balance = tuned.beta if beta is None else _weight(beta, "beta")
    equilibrium = tuned.gamma if gamma is None else _weight(gamma, "gamma")

    mbv = calculate_mbv(sd, size, weight, fast=fast, strict=strict)
    range_value = sd.maximum - sd.minimum
    csi = calculate_p_gmcsi(sd, size, weight, fast)
    upper = calculate_p_mpu(sd, size, weight, fast)
    lower = calculate_p_mpd(sd, size, weight, fast)
    gma = calculate_p_gma(sd, size, weight, balance, fast)
    mbts = calculate_p_mbts(sd, size, weight, fast)
    maei = calculate_maei(sd, size, weight, balance, equilibrium, fast)
    mchi = calculate_mchi(sd, size, weight, equilibrium, fast)
    gma_k = calculate_gma_k(sd, size)
    plain_mbts = calculate_mbts(sd)
    upper_spread = upper - csi
    lower_spread = csi - lower
    ai = 0.0 if range_value == 0.0 else (upper + lower - 2.0 * csi) / (2.0 * range_value)
    cr = 0.0 if range_value == 0.0 else mbv / range_value
    asymmetry_dominant = (
        "upper" if ai > 1e-12 else "lower" if ai < -1e-12 else "balanced"
    )
    admissible = weight >= alpha_floor(sd.n, size)
    metrics = {
        "GMA-k": gma_k,
        "P-MPU": upper,
        "P-MPD": lower,
        "P-GMA": gma,
        "MBV": mbv,
        "MBTS": plain_mbts,
        "P-MBTS": mbts,
        "P-GMCSI": csi,
        "MAEI": maei,
        "MCHI": mchi,
    }
    metrics["MI"] = csi
    metrics["CSI"] = csi
    deprecated = {
        "MI": csi,
        "MBV": mbv,
        "comparison": "MBV > MI" if mbv > csi else "MI > MBV" if csi > mbv else "MI == MBV",
        "deprecated": True,
        "note": "Not shift-invariant because MI is a level while MBV is a width.",
    }
    diagnostics: Dict[str, object] = {
        "corridor": {
            "MBV": mbv,
            "range": range_value,
            "corridor_ratio": cr,
            "alpha_floor": alpha_floor(sd.n, size),
            "admissible": admissible,
        },
        "asymmetry": {
            "index": ai,
            "upper_spread": upper_spread,
            "lower_spread": lower_spread,
            "dominant_side": asymmetry_dominant,
        },
        "core_spreads": {
            "MPU_minus_CSI": upper_spread,
            "CSI_minus_MPD": lower_spread,
            "dominant_side": "upper" if upper_spread > lower_spread else "lower" if lower_spread > upper_spread else "balanced",
        },
        "MI": csi,
        "MI_vs_MBV": deprecated,
        "parameters_source": {
            "k": "user" if supplied_k else "derived",
            "alpha": "user" if alpha is not None else "derived",
            "beta": "user" if beta is not None else "derived",
            "gamma": "user" if gamma is not None else "derived",
        },
    }
    explanations = {
        "corridor": "Corridor ratio is MBV divided by the observed range.",
        "asymmetry": "Positive asymmetry indicates upper expansion; negative indicates lower pull.",
        "core_spreads": "Upper and lower distances from P-GMCSI.",
    } if explain else {}

    digest = hashlib.sha256("\n".join(value.hex() for value in sd.values).encode("ascii")).hexdigest()
    standard_metrics: Optional[Dict[str, float]] = None
    alerts: Tuple[str, ...] = ()
    if compare_standard:
        mean_value = sd.mu
        median_value = statistics.median(sd.values)
        standard_metrics = {
            "mean": mean_value,
            "median": median_value,
            "standard_deviation": _population_std_welford(sd.values),
        }
        alert_list: List[str] = []
        if range_value != 0.0:
            median_diff = abs(mean_value - median_value)
            if median_diff > tolerance * range_value:
                alert_list.append(
                    "Blind-Spot Alert: mean differs from median by {:.6g} (> {:.0%} of data range).".format(
                        median_diff, tolerance
                    )
                )
            core_diff = abs(mean_value - csi)
            if core_diff > tolerance * range_value:
                alert_list.append(
                    "Blind-Spot Alert: mean differs from Core Truth (P-GMCSI) by {:.6g} (> {:.0%} of data range).".format(
                        core_diff, tolerance
                    )
                )
        alerts = tuple(alert_list)
    return MumoAnalysis(
        metrics=metrics,
        standard_metrics=standard_metrics,
        blind_spot_alerts=alerts,
        k=size,
        alpha=weight,
        beta=balance,
        gamma=equilibrium,
        routing="heap" if (not sized or sd.n > _HEAP_THRESHOLD) else "sorted",
        diagnostics=diagnostics,
        explanations=explanations,
        audit_stamp={
            "engine_version": __version__,
            "python_version": platform.python_version(),
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "row_count": str(sd.n),
            "data_sha256": digest,
        },
    )


def analyze_all(
    data: TypingIterable[float],
    k: Optional[int] = None,
    alpha: Optional[float] = None,
    beta: Optional[float] = None,
    gamma: Optional[float] = None,
    fraction: float = 0.05,
    compare_standard: bool = False,
    alert_tolerance: float = 0.1,
    fast: bool = False,
    strict: bool = False,
) -> MumoAnalysis:
    """Return all formulas and explanatory diagnostics."""
    return analyze_dataset(
        data, k=k, alpha=alpha, beta=beta, gamma=gamma,
        fraction=fraction, compare_standard=compare_standard,
        alert_tolerance=alert_tolerance, explain=True, fast=fast, strict=strict,
    )


def _time_values(times: Optional[Sequence[float]], count: int) -> List[float]:
    if times is None:
        return [float(index) for index in range(count)]
    if not isinstance(times, (list, tuple)):
        times = list(times)
    if len(times) != count:
        raise ValueError("times and values must have the same length")
    result = [_finite_float(value, "time") for value in times]
    if any(right <= left for left, right in zip(result, result[1:])):
        raise ValueError("times must be strictly increasing")
    return result


def risk_velocity(
    mbv_values: TypingIterable[float], times: Optional[Sequence[float]] = None
) -> List[float]:
    """Return finite differences of a rolling statistic as interval velocities."""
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
    mbv_values: TypingIterable[float], times: Optional[Sequence[float]] = None
) -> List[float]:
    """Return finite differences of adjacent rolling velocities, not derivatives."""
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


def shortfall_exposure(
    floor_values: TypingIterable[float],
    observations: TypingIterable[float],
    times: Optional[Sequence[float]] = None,
) -> float:
    """Integrate max(0, floor-observation) exactly over piecewise-linear intervals."""
    floors = [_finite_float(value, "floor value") for value in floor_values]
    spots = [_finite_float(value, "observation") for value in observations]
    if len(floors) != len(spots):
        raise ValueError("floor_values and observations must have the same length")
    if len(floors) < 2:
        raise ValueError("at least two points are required for integration")
    time_values = _time_values(times, len(floors))
    gaps = [floor - spot for floor, spot in zip(floors, spots)]
    areas: List[float] = []
    for g0, g1, left_time, right_time in zip(
        gaps, gaps[1:], time_values, time_values[1:]
    ):
        dt = right_time - left_time
        if g0 >= 0.0 and g1 >= 0.0:
            areas.append((g0 + g1) * dt / 2.0)
        elif g0 <= 0.0 and g1 <= 0.0:
            areas.append(0.0)
        else:
            tc = dt * g0 / (g0 - g1)
            areas.append(g0 * tc / 2.0 if g0 > 0.0 else g1 * (dt - tc) / 2.0)
    return math.fsum(areas)


def excess_exposure(
    ceiling_values: TypingIterable[float],
    observations: TypingIterable[float],
    times: Optional[Sequence[float]] = None,
) -> float:
    """Integrate max(0, observation-ceiling) exactly over piecewise-linear intervals."""
    ceilings = [_finite_float(value, "ceiling value") for value in ceiling_values]
    spots = [_finite_float(value, "observation") for value in observations]
    if len(ceilings) != len(spots):
        raise ValueError("ceiling_values and observations must have the same length")
    if len(ceilings) < 2:
        raise ValueError("at least two points are required for integration")
    time_values = _time_values(times, len(ceilings))
    gaps = [spot - ceiling for ceiling, spot in zip(ceilings, spots)]
    areas: List[float] = []
    for g0, g1, left_time, right_time in zip(
        gaps, gaps[1:], time_values, time_values[1:]
    ):
        dt = right_time - left_time
        if g0 >= 0.0 and g1 >= 0.0:
            areas.append((g0 + g1) * dt / 2.0)
        elif g0 <= 0.0 and g1 <= 0.0:
            areas.append(0.0)
        else:
            tc = dt * g0 / (g0 - g1)
            areas.append(g0 * tc / 2.0 if g0 > 0.0 else g1 * (dt - tc) / 2.0)
    return math.fsum(areas)


def cumulative_exposure(
    floor_values: TypingIterable[float],
    observations: TypingIterable[float],
    times: Optional[Sequence[float]] = None,
) -> float:
    """Integrate the signed net (floor-observation) gap; gains may offset losses."""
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


def _chunk_summary(data: TypingIterable[float], k: int) -> Tuple:
    size = _positive_integer(k, "k")
    upper: List[float] = []
    lower: List[float] = []
    rest_below_sum = _AccurateSum()
    rest_above_sum = _AccurateSum()
    rest_below_values: List[float] = []
    rest_above_values: List[float] = []
    count = 0
    for raw in data:
        value = _finite_float(raw, "data value")
        count += 1
        if len(upper) < size:
            heapq.heappush(upper, value)
        elif value > upper[0]:
            evicted = heapq.heapreplace(upper, value)
            rest_below_sum.add(evicted)
            rest_below_values.append(evicted)
        else:
            rest_below_sum.add(value)
            rest_below_values.append(value)
        if len(lower) < size:
            heapq.heappush(lower, -value)
        elif value < -lower[0]:
            evicted = heapq.heapreplace(lower, -value)
            rest_above_sum.add(-evicted)
            rest_above_values.append(-evicted)
        else:
            rest_above_sum.add(value)
            rest_above_values.append(value)
    return (
        count,
        rest_below_sum.total(),
        rest_above_sum.total(),
        upper,
        lower,
        rest_below_values,
        rest_above_values,
    )


def calculate_boundary_metrics_parallel(
    chunks: TypingIterable[TypingIterable[float]],
    k: Optional[int] = None,
    alpha: Optional[float] = None,
    workers: Optional[int] = None,
    executor: str = "thread",
) -> Dict[str, float]:
    """Merge chunk boundary summaries with serial, thread or process executors."""
    if alpha is None:
        raise ValueError(
            "alpha must be given explicitly for streamed data; it can only be derived "
            "when the data are in memory"
        )
    if k is None:
        raise ValueError("k must be given explicitly for streamed data")
    size = _positive_integer(k, "k")
    weight = _weight(alpha, "alpha")
    if executor not in ("serial", "thread", "process"):
        raise ValueError("executor must be one of: serial, thread, process")
    if workers is not None:
        worker_count = _positive_integer(workers, "workers")
    else:
        worker_count = 4

    upper: List[float] = []
    lower: List[float] = []
    rest_below = _AccurateSum()
    rest_above = _AccurateSum()
    count = 0

    def merge(summary: Tuple) -> None:
        nonlocal count
        (
            chunk_count,
            chunk_rest_below,
            chunk_rest_above,
            chunk_upper,
            chunk_lower,
            chunk_rest_below_values,
            chunk_rest_above_values,
        ) = summary
        count += chunk_count
        for value in list(chunk_upper) + list(chunk_rest_below_values):
            if len(upper) < size:
                heapq.heappush(upper, value)
            elif value > upper[0]:
                evicted = heapq.heapreplace(upper, value)
                rest_below.add(evicted)
            else:
                rest_below.add(value)
        for negated in list(chunk_lower) + [-value for value in chunk_rest_above_values]:
            if len(lower) < size:
                heapq.heappush(lower, negated)
            elif negated > lower[0]:
                evicted = heapq.heapreplace(lower, negated)
                rest_above.add(-evicted)
            else:
                rest_above.add(-negated)

    summaries: List[Tuple] = []
    chunk_list = list(chunks)
    if executor == "serial":
        summaries = [_chunk_summary(chunk, size) for chunk in chunk_list]
    elif executor == "thread":
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            for summary in pool.map(lambda chunk: _chunk_summary(chunk, size), chunk_list):
                merge(summary)
        summaries = []
    else:
        with ProcessPoolExecutor(max_workers=worker_count) as pool:
            for summary in pool.map(_chunk_summary, chunk_list, [size] * len(chunk_list)):
                merge(summary)
        summaries = []
    if executor == "serial":
        for summary in summaries:
            merge(summary)
    if count < 2:
        raise ValueError("data must contain at least two values")
    size = _slice_size(size, count)
    top_mean = math.fsum(upper) / size
    bottom_mean = -math.fsum(lower) / size
    top_rest_mean = rest_below.total() / (count - size)
    bottom_rest_mean = rest_above.total() / (count - size)
    p_mpu = weight * top_mean + (1.0 - weight) * top_rest_mean
    p_mpd = weight * bottom_mean + (1.0 - weight) * bottom_rest_mean
    return {"P-MPU": p_mpu, "P-MPD": p_mpd, "MBV": p_mpu - p_mpd}


class RollingMumo:
    """Maintain a sorted rolling window and report P-MPU/P-MPD/MBV/CR."""

    def __init__(self, window: int, k: Optional[int] = None, alpha: Optional[float] = None) -> None:
        window_value = _positive_integer(window, "window")
        if window_value < 3:
            raise ValueError("window must be at least 3")
        if k is not None:
            size = _slice_size(k, window_value)
            if 2 * size >= window_value:
                raise ValueError("2*k must be less than window")
        else:
            size = None
        if alpha is not None:
            _weight(alpha, "alpha")
        self.window = window_value
        self.k = size
        self.alpha = alpha
        self.values: List[float] = []
        self.queue: deque = deque()

    def update(self, value: float) -> Optional[Dict[str, float]]:
        finite = _finite_float(value, "value")
        if len(self.queue) == self.window:
            removed = self.queue.popleft()
            index = bisect.bisect_left(self.values, removed)
            if index < len(self.values) and self.values[index] == removed:
                self.values.pop(index)
        self.queue.append(finite)
        bisect.insort(self.values, finite)
        if len(self.queue) < self.window:
            return None
        sd = _SortedData(list(self.queue))
        size = self.k if self.k is not None else autotune_parameters(sd).k
        if 2 * size >= sd.n:
            raise ValueError("2*k must be less than window")
        weight = (
            _derive_parameters(sd, size).alpha
            if self.alpha is None else _weight(self.alpha, "alpha")
        )
        p_mpu = calculate_p_mpu(sd, size, weight)
        p_mpd = calculate_p_mpd(sd, size, weight)
        mbv = p_mpu - p_mpd
        spread = sd.maximum - sd.minimum
        return {
            "P-MPU": p_mpu,
            "P-MPD": p_mpd,
            "MBV": mbv,
            "corridor_ratio": 0.0 if spread == 0.0 else mbv / spread,
        }


def _matrix(values: TypingIterable[TypingIterable[float]], name: str) -> List[List[float]]:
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


def boundary_grid(
    series: TypingIterable[TypingIterable[float]],
    parameter_sets: TypingIterable[Tuple[Optional[int], Optional[float], Optional[float], Optional[float]]],
) -> List[List[Dict[str, float]]]:
    """Return result[parameter_set][series] for every requested parameter set."""
    if isinstance(series, (str, bytes)):
        raise TypeError("series must be a list of datasets or one dataset")
    try:
        rows = list(series)
    except TypeError as exc:
        raise TypeError("series must be iterable") from exc
    if not rows:
        return []
    if all(not isinstance(row, (list, tuple)) for row in rows):
        datasets = [_SortedData(rows)]
    else:
        datasets = [_SortedData(row) for row in rows]
    parameter_rows = list(parameter_sets)
    result: List[List[Dict[str, float]]] = []
    for k, alpha, beta, gamma in parameter_rows:
        column: List[Dict[str, float]] = []
        for sd in datasets:
            size = _derive_parameters(sd).k if k is None else _slice_size(k, sd.n)
            tuned = _derive_parameters(sd, size)
            weight = tuned.alpha if alpha is None else _weight(alpha, "alpha")
            balance = tuned.beta if beta is None else _weight(beta, "beta")
            equilibrium = tuned.gamma if gamma is None else _weight(gamma, "gamma")
            p_mpu = calculate_p_mpu(sd, size, weight)
            p_mpd = calculate_p_mpd(sd, size, weight)
            mbv = p_mpu - p_mpd
            column.append({
                "P-MPU": p_mpu,
                "P-MPD": p_mpd,
                "MBV": mbv,
                "P-GMA": calculate_p_gma(sd, size, weight, balance),
                "P-GMCSI": calculate_p_gmcsi(sd, size, weight),
                "MAEI": calculate_maei(sd, size, weight, balance, equilibrium),
            })
        result.append(column)
    return result


def boundary_matrix(
    data: TypingIterable[TypingIterable[float]],
    k: Optional[int] = None,
    alpha: Optional[float] = None,
) -> List[Tuple[float, float, float]]:
    """Return (P-MPU, P-MPD, MBV) for each row."""
    rows = _matrix(data, "data")
    output: List[Tuple[float, float, float]] = []
    for row in rows:
        sd = _SortedData(row)
        size = autotune_parameters(sd).k if k is None else _slice_size(k, sd.n)
        weight = _derive_parameters(sd, size).alpha if alpha is None else _weight(alpha, "alpha")
        upper = calculate_p_mpu(sd, size, weight)
        lower = calculate_p_mpd(sd, size, weight)
        output.append((upper, lower, upper - lower))
    return output


def matrix_multiply(
    omega: TypingIterable[TypingIterable[float]],
    data: TypingIterable[TypingIterable[float]],
) -> List[List[float]]:
    """Deprecated generic matrix product Y = Omega * X, not a Mumo operation."""
    warnings.warn(
        "generic matrix product, not a Mumo operation",
        DeprecationWarning,
        stacklevel=2,
    )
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


def main() -> int:
    """Run an interactive prompt for calculating Mumo formulas."""
    print("Mumo Framework interactive calculator")
    try:
        while True:
            try:
                data = _read_interactive_dataset()
                sd = _SortedData(data)
                if sd.n < 3:
                    raise ValueError("at least three data values are required")
                maximum = (sd.n - 1) // 2
                k = int(input("Boundary/core size k (1 to {}): ".format(maximum)))
                if k < 1 or k > maximum:
                    raise ValueError("k must be in the requested range")
                alpha = _weight(float(input("alpha (0 to 1): ").strip()), "alpha")
                beta = _weight(float(input("beta (0 to 1): ").strip()), "beta")
                gamma = _weight(float(input("gamma (0 to 1): ").strip()), "gamma")
                analysis = analyze_dataset(
                    sd, k=k, alpha=alpha, beta=beta, gamma=gamma,
                    compare_standard=False,
                )
                for name, result in analysis.metrics.items():
                    print("{:10s} {:.10g}".format(name + ":", result))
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
    calculate_p_mbts = staticmethod(calculate_p_mbts)
    calculate_p_gmcsi = staticmethod(calculate_p_gmcsi)
    calculate_maei = staticmethod(calculate_maei)
    calculate_mchi = staticmethod(calculate_mchi)
    corridor_ratio = staticmethod(corridor_ratio)
    asymmetry_index = staticmethod(asymmetry_index)
    alpha_floor = staticmethod(alpha_floor)
    calculate_boundary_metrics_parallel = staticmethod(calculate_boundary_metrics_parallel)
    autotune_parameters = staticmethod(autotune_parameters)
    risk_velocity = staticmethod(risk_velocity)
    risk_acceleration = staticmethod(risk_acceleration)
    shortfall_exposure = staticmethod(shortfall_exposure)
    excess_exposure = staticmethod(excess_exposure)
    cumulative_exposure = staticmethod(cumulative_exposure)
    boundary_grid = staticmethod(boundary_grid)
    boundary_matrix = staticmethod(boundary_matrix)
    RollingMumo = RollingMumo
    matrix_multiply = staticmethod(matrix_multiply)


__all__ = [
    "ASYMMETRY_AMBER_THRESHOLD",
    "ALERT_RANGE_TOLERANCE",
    "CorridorInversionWarning",
    "MumoAnalysis",
    "MumoEngine",
    "MumoParameters",
    "RollingMumo",
    "__version__",
    "alpha_floor",
    "analyze_dataset",
    "analyze_all",
    "asymmetry_index",
    "autotune_parameters",
    "boundary_grid",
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
    "corridor_ratio",
    "cumulative_exposure",
    "excess_exposure",
    "main",
    "matrix_multiply",
    "risk_acceleration",
    "risk_velocity",
    "shortfall_exposure",
]


if __name__ == "__main__":
    raise SystemExit(main())
