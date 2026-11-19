"""Optional matplotlib visualization helpers."""

from __future__ import annotations

from typing import Any, Optional


def plot_analysis(results: Any, path: Optional[str] = None) -> Any:
    """Plot parametric bounds, MI, and upper/lower core-relative spreads."""
    try:
        import matplotlib.pyplot as pyplot
    except ImportError as exc:
        raise ImportError(
            'Visualization requires the plot extra: pip install "mumo-engine[plot]"'
        ) from exc
    metrics = results.metrics
    diagnostics = results.diagnostics
    figure, axes = pyplot.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(
        ["MPD", "MI / CSI", "MPU"],
        [
            metrics["P-MPD"],
            metrics["MI"],
            metrics["P-MPU"],
        ],
        color=["#4c78a8", "#72b7b2", "#f58518"],
    )
    axes[0].set_title("Core and parametric bounds")
    axes[0].set_ylabel("Value")
    spreads = diagnostics["core_spreads"]
    axes[1].bar(
        ["MPU - CSI", "CSI - MPD"],
        [spreads["MPU_minus_CSI"], spreads["CSI_minus_MPD"]],
        color=["#f58518", "#4c78a8"],
    )
    axes[1].set_title("Core-relative spreads")
    figure.tight_layout()
    if path is not None:
        figure.savefig(path)
    return figure


__all__ = ["plot_analysis"]
