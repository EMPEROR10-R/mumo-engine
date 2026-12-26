"""Load data, run Mumo formulas and compare them with standard statistics."""

import argparse
import math
import os
import random
import statistics
from pathlib import Path

from mumo.connectors import connect_data
from mumo_framework import analyze_all


def load_data(source, column=None):
    """Return (numbers, blank_count) from a supported source."""
    path = Path(os.fspath(source)) if isinstance(source, (str, os.PathLike)) else None
    values, blanks = [], 0
    for number, raw in enumerate(connect_data(source, column=column), 1):
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            blanks += 1
            continue
        if path is None and isinstance(raw, (bool, str, bytes)):
            raise TypeError("list values must be real numbers")
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("row {}: {!r} is not a number".format(number, raw)) from exc
        if not math.isfinite(value):
            raise ValueError("row {}: {!r} is not a finite number".format(number, raw))
        values.append(value)
    if path is not None and not values:
        if path.is_file() and path.stat().st_size == 0:
            raise ValueError("the file is empty")
        raise ValueError("the file contains no data rows")
    return values, blanks


def _standard_measures(data, k):
    ordered = sorted(data)
    quarters = statistics.quantiles(data, n=4, method="inclusive")
    cuts = statistics.quantiles(data, n=20, method="inclusive")
    mean = statistics.fmean(data)
    median = statistics.median(data)
    trimmed = statistics.fmean(ordered[k:-k] or ordered)
    return {
        "mean": mean,
        "median": median,
        "trimmed mean": trimmed,
        "95th percentile": cuts[-1],
        "maximum": ordered[-1],
        "5th percentile": cuts[0],
        "minimum": ordered[0],
        "bottom-k mean": statistics.fmean(ordered[:k]),
        "standard deviation": statistics.pstdev(data),
        "IQR": quarters[2] - quarters[0],
        "range": ordered[-1] - ordered[0],
    }


def _mumo_measures(data, k, alpha, gamma):
    result = analyze_all(data, k=k, alpha=alpha, gamma=gamma)
    metrics = result.metrics
    return {
        "P-GMCSI": metrics["P-GMCSI"],
        "MPU": metrics["MPU"],
        "P-MPU": metrics["P-MPU"],
        "MPD": metrics["MPD"],
        "P-MPD": metrics["P-MPD"],
        "MBV": metrics["MBV"],
        "GMA": metrics["GMA"],
        "P-GMA": metrics["P-GMA"],
        "MAEI": metrics["MAEI"],
    }


def _all_measures(data, k, alpha, gamma):
    values = _standard_measures(data, k)
    values.update(_mumo_measures(data, k, alpha, gamma))
    return values


def _row(question, mumo_values, standard_values, everyday, technical):
    differences = {
        "{} - {}".format(mumo_name, standard_name): mumo_value - standard_value
        for mumo_name, mumo_value in mumo_values.items()
        for standard_name, standard_value in standard_values.items()
    }
    return {
        "question": question,
        "mumo": mumo_values,
        "standard": standard_values,
        "differences": differences,
        "everyday": everyday,
        "technical": technical,
    }


def _stability_check(data, k, alpha, gamma, bootstrap_samples, seed):
    if isinstance(bootstrap_samples, bool) or not isinstance(bootstrap_samples, int):
        raise TypeError("bootstrap_samples must be an integer")
    if bootstrap_samples <= 0:
        raise ValueError("bootstrap_samples must be positive")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")

    rng = random.Random(seed)
    n = len(data)
    samples = {name: [] for name in _all_measures(data, k, alpha, gamma)}
    for _ in range(bootstrap_samples):
        resample = [data[rng.randrange(n)] for _ in range(n)]
        values = _all_measures(resample, k, alpha, gamma)
        for name, value in values.items():
            samples[name].append(value)

    bootstrap_sd = {
        name: statistics.pstdev(values)
        for name, values in samples.items()
    }
    spread = max(data) - min(data)
    extreme = max(data) + (spread if spread != 0.0 else 1.0)
    before = _all_measures(data, k, alpha, gamma)
    after = _all_measures(data + [extreme], k, alpha, gamma)
    extreme_change = {
        name: after[name] - before[name]
        for name in before
    }

    pairs = [
        ("P-GMCSI", "mean"),
        ("P-GMCSI", "median"),
        ("P-GMCSI", "trimmed mean"),
        ("MPU", "95th percentile"),
        ("MPU", "maximum"),
        ("P-MPU", "95th percentile"),
        ("P-MPU", "maximum"),
        ("MPD", "5th percentile"),
        ("MPD", "minimum"),
        ("MPD", "bottom-k mean"),
        ("P-MPD", "5th percentile"),
        ("P-MPD", "minimum"),
        ("P-MPD", "bottom-k mean"),
        ("MBV", "standard deviation"),
        ("MBV", "IQR"),
        ("MBV", "range"),
        ("GMA", "mean"),
        ("GMA", "median"),
        ("P-GMA", "mean"),
        ("P-GMA", "median"),
        ("MAEI", "mean"),
        ("MAEI", "median"),
    ]
    comparisons = []
    for mumo_name, standard_name in pairs:
        bootstrap_difference = (
            bootstrap_sd[mumo_name] - bootstrap_sd[standard_name]
        )
        extreme_difference = (
            abs(extreme_change[mumo_name]) - abs(extreme_change[standard_name])
        )
        comparisons.append({
            "mumo": mumo_name,
            "standard": standard_name,
            "bootstrap_sd_mumo": bootstrap_sd[mumo_name],
            "bootstrap_sd_standard": bootstrap_sd[standard_name],
            "bootstrap_sd_difference": bootstrap_difference,
            "extreme_change_mumo": extreme_change[mumo_name],
            "extreme_change_standard": extreme_change[standard_name],
            "extreme_change_difference": extreme_difference,
            "bootstrap_evidence": (
                "lower bootstrap variability"
                if bootstrap_difference < 0.0
                else "higher bootstrap variability"
                if bootstrap_difference > 0.0
                else "equal bootstrap variability"
            ),
            "extreme_evidence": (
                "smaller absolute extreme-value change"
                if extreme_difference < 0.0
                else "larger absolute extreme-value change"
                if extreme_difference > 0.0
                else "equal absolute extreme-value change"
            ),
        })
    return {
        "bootstrap_samples": bootstrap_samples,
        "seed": seed,
        "bootstrap_sd": bootstrap_sd,
        "extreme_change": extreme_change,
        "comparisons": comparisons,
        "caveat": (
            "No winner is declared. The evidence is descriptive and limited "
            "to this dataset, seed and one added extreme value."
        ),
    }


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
    """Return Mumo results, standard statistics and plain/technical notes."""
    if not isinstance(stability, bool):
        raise TypeError("stability must be a boolean")
    data, blanks = load_data(source, column)
    result = analyze_all(data, k=k, alpha=alpha, gamma=gamma)
    metrics, k, n = result.metrics, result.k, len(data)
    standard = _standard_measures(data, k)
    rows = [
        _row(
            "What is a typical value?",
            {"P-GMCSI": metrics["P-GMCSI"]},
            {
                "mean": standard["mean"],
                "median": standard["median"],
                "trimmed mean": standard["trimmed mean"],
            },
            "P-GMCSI is a central value that gives extra trust to the middle.",
            "P-GMCSI uses a central k-group and its remainder; mean and median "
            "measure different kinds of centre. Trimmed mean removes k values "
            "from each end. They are not equivalent and have different outlier sensitivity.",
        ),
        _row(
            "How high is the high side?",
            {"MPU": metrics["MPU"], "P-MPU": metrics["P-MPU"]},
            {
                "95th percentile": standard["95th percentile"],
                "maximum": standard["maximum"],
            },
            "MPU and P-MPU describe an upper side, not a percentile.",
            "MPU gives equal trust to the top-k mean and remainder; P-MPU "
            "adjusts that trust with p. Percentiles and maximum are order-statistic "
            "measures with different sensitivity to extremes.",
        ),
        _row(
            "How low is the low side?",
            {"MPD": metrics["MPD"], "P-MPD": metrics["P-MPD"]},
            {
                "5th percentile": standard["5th percentile"],
                "minimum": standard["minimum"],
                "bottom-k mean": standard["bottom-k mean"],
            },
            "MPD and P-MPD describe a lower side, not a percentile.",
            "MPD gives equal trust to the bottom-k mean and remainder; P-MPD "
            "adjusts that trust. Percentiles, minimum and bottom-k mean are "
            "different summaries and are not equivalent.",
        ),
        _row(
            "How spread out is the data?",
            {"MBV": metrics["MBV"]},
            {
                "standard deviation": standard["standard deviation"],
                "IQR": standard["IQR"],
                "range": standard["range"],
            },
            "MBV is a corridor width, while standard deviation is a different spread measure.",
            "MBV is P-MPU-P-MPD and is sensitive to tail slices; standard "
            "deviation, IQR and range use different definitions and outlier sensitivity.",
        ),
        _row(
            "How balanced is the data?",
            {
                "GMA": metrics["GMA"],
                "P-GMA": metrics["P-GMA"],
                "MAEI": metrics["MAEI"],
            },
            {"mean": standard["mean"], "median": standard["median"]},
            "GMA, P-GMA and MAEI are balance/centre summaries, not the mean or median.",
            "GMA is equal-trust balance; P-GMA is adjustable balance; MAEI "
            "blends balance and centre. Mean and median have different outlier sensitivity.",
        ),
    ]

    plain = []
    if standard["range"] == 0.0:
        plain.append("All values are the same.")
    else:
        if abs(standard["mean"] - standard["median"]) > 0.1 * standard["range"]:
            plain.append("The average and middle value are far apart, so do not rely on the average alone.")
        else:
            plain.append("The average and middle value are close.")
        lean = metrics["P-MPU"] + metrics["P-MPD"] - 2 * metrics["P-GMCSI"]
        if result.diagnostics["corridor"]["admissible"]:
            side = (
                "higher"
                if lean > 0.02 * standard["range"]
                else "lower"
                if lean < -0.02 * standard["range"]
                else None
            )
            plain.append(
                "The data stretches further on the {} side.".format(side)
                if side
                else "Both sides stretch about equally."
            )
        else:
            plain.append("p is too low here, so the boundaries are inverted.")
    if n < 20:
        plain.append("There are fewer than 20 values, so treat this with caution.")
    plain.append(
        "Descriptive summaries, not forecasts or probabilities, and not outlier-proof."
    )
    plain.append(
        "MBV does not replace standard deviation; valid width only when p >= 2*k/n."
    )

    output = {
        "n": n,
        "blank_cells_skipped": blanks,
        "k": k,
        "alpha": result.alpha,
        "p": 2.0 * result.alpha,
        "gamma": result.gamma,
        "rows": rows,
        "plain_summary": plain,
        "formula_parameters": result.formula_parameters,
        "calculation_steps": result.calculation_steps,
    }
    if stability:
        output["stability"] = _stability_check(
            data,
            k,
            result.alpha,
            result.gamma,
            bootstrap_samples,
            seed,
        )
    return output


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
    """Return the comparison as readable text."""
    out = compare(
        source,
        column,
        k,
        alpha,
        gamma,
        stability,
        bootstrap_samples,
        seed,
    )
    lines = [
        "{} values (k={}, alpha={:.3f}, p={:.3f}, gamma={:.3f}, "
        "blanks skipped: {})".format(
            out["n"],
            out["k"],
            out["alpha"],
            out["p"],
            out["gamma"],
            out["blank_cells_skipped"],
        )
    ]
    lines.extend([
        "Basic formulas: k={}; MPU, MPD and GMA.".format(out["k"]),
        "P formulas: k={}, alpha={:.3f}, p={:.3f}; "
        "P-MPU, P-MPD, P-GMA, P-GMCSI, P-MBTS, MBV, MAEI and MCHI.".format(
            out["k"], out["alpha"], out["p"]
        ),
    ])
    for item in out["rows"]:
        lines += ["", item["question"]]
        lines.append(
            "  Mumo: " + ", ".join(
                "{} = {:.6g}".format(name, value)
                for name, value in item["mumo"].items()
            )
        )
        lines.append(
            "  Standard: " + ", ".join(
                "{} = {:.6g}".format(name, value)
                for name, value in item["standard"].items()
            )
        )
        lines.append(
            "  Differences: " + ", ".join(
                "{} = {:.6g}".format(name, value)
                for name, value in item["differences"].items()
            )
        )
        lines.append("  Everyday: " + item["everyday"])
        if technical:
            lines.append("  Statistician's note: " + item["technical"])
    lines += ["", "Calculation steps:"]
    lines.extend(
        "- {}: {}".format(name, step)
        for name, step in out["calculation_steps"].items()
    )
    if stability:
        lines += ["", "Stability check:"]
        stability_output = out["stability"]
        lines.append(
            "  Bootstrap samples={}, seed={}.".format(
                stability_output["bootstrap_samples"],
                stability_output["seed"],
            )
        )
        for comparison in stability_output["comparisons"]:
            lines.append(
                "  {} vs {}: bootstrap {}, extreme-value change {} "
                "(bootstrap SD difference {:.6g}; extreme-change difference {:.6g}).".format(
                    comparison["mumo"],
                    comparison["standard"],
                    comparison["bootstrap_evidence"],
                    comparison["extreme_evidence"],
                    comparison["bootstrap_sd_difference"],
                    comparison["extreme_change_difference"],
                )
            )
        lines.append("  " + stability_output["caveat"])
    lines += ["", "In plain words:"]
    lines.extend("- " + text for text in out["plain_summary"])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(prog="mumo_compare")
    parser.add_argument("file")
    parser.add_argument("column", nargs="?")
    parser.add_argument("--k", type=int)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--technical", action="store_true")
    parser.add_argument("--stability", action="store_true")
    parser.add_argument("--bootstrap-samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    print(report(
        args.file,
        args.column,
        args.k,
        args.alpha,
        args.gamma,
        args.technical,
        args.stability,
        args.bootstrap_samples,
        args.seed,
    ))


if __name__ == "__main__":
    main()
