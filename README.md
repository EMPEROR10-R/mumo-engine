# Mumo Framework Engine

**mumo-engine 1.1.1** is a Python library for parametric data
boundaries, consensus metrics, and risk-corridor calculations.

This project is a collaboration between you and GitHub Copilot: the
mathematical formulas come from your own design and thinking, while GitHub
Copilot assists with coding and implementation.

The active API centers on the parametric formulas and their generalized
counterparts. The original foundational formulas are retained below as
historical background only; they are not implemented or called by the package.

## Historical foundational tier

The first Mumo formulation described three unweighted formulas for a sorted
dataset `x_1 <= ... <= x_n`:

* **MPU (Mumo Potential Upside):**
  `(x_n + mean(x_1, ..., x_(n-1))) / 2`
* **MPD (Mumo Potential Downside):**
  `(x_1 + mean(x_2, ..., x_n)) / 2`
* **MA (Mumo Average):** `(MPU + MPD) / 2`

These formulas are documented as historical context, not part of the active
execution tier or public Python API. The current parametric baselines replace
the single-edge weighting with configurable boundary slices.

## Active formulas

For `n` observations, `k` boundary observations, and `alpha` in `[0, 1]`:

* **P-MPU:** `alpha * mean(top k) + (1 - alpha) * mean(all except top k)`;
  an upper-side boundary estimate, not the maximum or a guaranteed ceiling.
* **P-MPD:** `alpha * mean(bottom k) + (1 - alpha) * mean(all except bottom k)`;
  a lower-side boundary estimate, not the minimum or a guaranteed floor.
* **P-GMA:** `beta * P-MPU + (1 - beta) * P-MPD`, a weighted center of the
  upper- and lower-side boundary estimates.
* **GMA-k:** the mean of the unweighted upper and lower generalized
  boundaries, balancing each `k`-slice mean with its remaining-data mean.
* **MBV:** `P-MPU - P-MPD`, the distance between the boundary estimates; it is
  not a standard deviation or a probability interval.
* **P-GMCSI:** weighted mean of the centered contiguous `k`-value core and all
  values outside that core; the core reference is also called `CSI` or `MI`.
* **MAEI:** `gamma * P-GMA + (1 - gamma) * P-GMCSI`, blending boundary center
  and core reference.
* **MBTS / P-MBTS:** unweighted / alpha-weighted tension values using the edge
  range and, for P-MBTS, the mean remaining after removing both boundary
  slices. P-MBTS requires `2 * k < n`; these are tension summaries, not
  probabilities.
* **MCHI:** `gamma * P-MBTS + (1 - gamma) * P-GMCSI`, blending tension and
  the core reference.

The names "upper boundary" and "lower boundary" describe the role of these
statistics, not hard limits. For example, with `[10, 12, 14, 16, 30]`,
`k=1`, and `alpha=0.6`, P-MPU is `23.2` while the observed maximum is `30`.
Likewise, P-MPD need not equal or cap the observed minimum. The historical
unweighted MPU is `(maximum + mean(all other values)) / 2`; it is also a
ceiling-like summary, not the maximum itself. Historical MPU, MPD, and MA
remain documentation-only and are not executable formulas in the library.

The parametric boundary functions accept an explicit `k` and `alpha`. Sized
inputs up to 2,048 values use sorted boundary slices; larger inputs and
unsized iterables use bounded heaps for the primary parametric boundary means.
The primary boundary functions consume an iterable once and use O(k) memory.
Full exact `analyze_dataset` results also include order-dependent core
calculations, so retain the finite dataset in memory.

Use `calculate_boundary_metrics_parallel(chunks, k, alpha)` to merge
bounded top-k/bottom-k summaries from independent chunks. `fast=True` on
primary boundary calculations enables a lazy NumPy path and uses Numba when it
is installed:

```shell
python -m pip install "mumo-engine[fast]"
```

The standard installation remains zero-dependency. For a large local file,
`connect_data(path, column=..., chunk_size=100_000)` lazily yields values from
CSV, TSV, JSONL, TXT, SQLite, Parquet, and Excel sources. It also accepts
SQLAlchemy-style DB cursors and HTTP(S), S3, or Google Cloud Storage URLs;
Parquet/Excel and cloud backends are imported only when needed. Install
optional connector dependencies with `mumo-engine[data]`, `mumo-engine[cloud]`,
or `mumo-engine[db]`.

The connector pre-flight RAM guard estimates working memory at four times the
local file size and warns when that estimate is large relative to available
memory. This is a conservative heuristic, not a guarantee. Connectors always read incrementally;
the guard does not change exact-analysis memory requirements. For the primary
heap formulas, use a chunked stream directly.

## Self-calibration

`autotune_parameters(data, fraction=...)` returns `k`, `alpha`, `beta`, and
`gamma` in a `MumoParameters` value. The default fraction is 5%; `k` is
bounded so that both the slice and its remainder are nonempty. Alpha and beta
are derived from the observed range, mean, and optional MBV baseline, then
clamped to `[0, 1]`. When the returned `k` is used with P-MBTS, MAEI, or MCHI,
it must satisfy `2 * k < n`.

`analyze_dataset` uses those calibrated values when parameters are omitted.
Any explicit `k`, `alpha`, `beta`, or `gamma` takes precedence over
autotuning.

## Standard comparison and Blind-Spot Alerts

Set `compare_standard=True` in `analyze_dataset` to return the arithmetic
mean, median, and population standard deviation alongside the Mumo formulas.
The standard mean is compared with P-MPU, P-MPD, and **Core Truth**
(P-GMCSI). A Blind-Spot Alert is emitted for each difference exceeding
`alert_tolerance * (max(data) - min(data))`; the default tolerance is 10% of
the observed range.

```python
from mumo_framework import analyze_dataset

data = [12.0, 15.2, 11.8, 45.0, 14.1, 13.9, 10.5]
analysis = analyze_dataset(
    data,
    k=2,                 # explicit overrides are preserved
    alpha=0.7,
    compare_standard=True,
)

print(analysis.metrics["P-MPU"])
print(analysis.standard_metrics)
for alert in analysis.blind_spot_alerts:
    print(alert)
```

`MumoAnalysis` contains `metrics`, optional `standard_metrics`,
`blind_spot_alerts`, the chosen parameters, primary boundary routing
(`"sorted"` or `"heap"`), and `diagnostics`. `MI` is defined here as the
`P-GMCSI` Core Truth reference (also exposed as `CSI`). Diagnostic comparisons
report `MBV > MI` as a wide corridor relative to the index and `MI > MBV` as a
tight/compressed corridor relative to the index. They also report `MPU - CSI`
and `CSI - MPD`: a larger upper spread indicates stronger upside expansion;
a larger lower spread indicates heavier downside exposure. Pass `explain=True`
to include plain-English explanations in the result.

```python
from mumo_framework import analyze_all

result = analyze_all([10, 11, 12, 14, 30], k=1, alpha=0.7)
print(result.diagnostics["MI_vs_MBV"])
print(result.diagnostics["core_spreads"])
```

## Public API and interactive guide

The convenience namespace exposes the same core formulas and discovery tools:

```python
import mumo

print(mumo.guide())
print(mumo.list_formulas())
data = mumo.sample_data(kind="noisy_finance", rows=1000)
result = mumo.analyze_all(data)
print(result.explanations)
```

`mumo.sample_data()` also supports `iot_spikes` and `skewed_sales` without
external dependencies. Call `mumo.guide(topic="r")` for the R bridge or
`mumo.guide(topic="enterprise")` for streaming and deployment notes.
`mumo.check_device()` reports available CPU/RAM and a recommended chunk size.
Numeric CSV values are returned as text by the connector, so convert them
explicitly when calculating:

```python
values = (float(value) for value in mumo.connect_data("prices.csv", column="close"))
print(mumo.calculate_p_mpu(values, k=50, alpha=0.7))
```

## Executive reports, visualization, exports, and CLI

Exact analysis objects can be rendered as an executive summary, a reproducible
JSON record, or an HTML report. Reports include traffic-light status,
Blind-Spot checks, MI/MBV and core-spread cards, and an audit stamp containing
the dataset digest, row count, engine/Python versions, and UTC creation time.

```python
result = mumo.analyze_all(mumo.sample_data(rows=500))
print(result.executive_summary())
result.to_html_report("report.html")
print(result.to_json())
```

`mumo.plot_analysis(result)` lazily uses matplotlib. `mumo.to_excel(result,
"report.xlsx")` and `mumo.to_pdf(result, "report.pdf")` lazily use openpyxl
and reportlab. Optional extras are `[fast]`, `[plot]`, `[data]`, `[cloud]`,
`[db]`, `[export]`, and `[all]`; the base install stays dependency-free.

```shell
mumo-engine guide
mumo-engine guide --topic enterprise
mumo-engine formulas
mumo-engine benchmark --rows 100000
mumo-engine analyze --data "10, 11, 12, 14, 30" --json
mumo-engine serve --host 127.0.0.1 --port 8000
```

The local JSON service provides `GET /health` and `POST /analyze` (a JSON
object with a numeric `data` list). Keep it bound to localhost unless you add
your own authentication and network controls.

## Advanced calculus and matrix extensions

* `risk_velocity(mbv_values, times=None)` calculates first differences per
  time interval.
* `risk_acceleration(mbv_values, times=None)` calculates differences between
  adjacent velocity intervals.
* `cumulative_exposure(floor_values, observations, times=None)` integrates
  `floor - observation` using the trapezoidal rule.
* `boundary_matrix(data, k, alpha=...)` calculates P-MPU, P-MPD, and MBV for
  each row.
* `matrix_multiply(omega, data)` calculates `omega * data` for compatible
  rectangular matrices.

## Installation and use

```shell
python -m pip install mumo-engine
```

Install optional capabilities as needed:

```shell
python -m pip install "mumo-engine[fast]"
python -m pip install "mumo-engine[plot,data,cloud,db,export]"
# Or install every optional extra:
python -m pip install "mumo-engine[all]"
```

Install the test runner and execute the regression suite with:

```shell
python -m pip install "mumo-engine[test]"
python -m pytest
```

Or install the checkout in editable mode:

```shell
python -m pip install -e .
```

```python
from mumo_framework import MumoEngine

data = [12.0, 15.2, 11.8, 45.0, 14.1, 13.9, 10.5]
p_mpu = MumoEngine.calculate_p_mpu(data, k=2, alpha=0.7)
p_mpd = MumoEngine.calculate_p_mpd(data, k=2, alpha=0.7)
mbv = MumoEngine.calculate_mbv(data, k=2, alpha=0.7)
print(p_mpu, p_mpd, mbv)
```

For an unsized stream, pass a known `k` to a primary boundary function:

```python
p_mpu = MumoEngine.calculate_p_mpu((read_value() for _ in range(100_000)), k=500)
```

Run the interactive calculator with `python -m mumo_framework`; it accepts
comma- or whitespace-separated values and can optionally compare standard
metrics. Run the desktop interface with `mumo-framework-gui` or
`python -m mumo_gui`.

## License

MIT. See [LICENSE](./LICENSE).

## What's New in v1.1.0

- Constant-space-in-input-size primary boundary formulas using O(k) heaps,
  stable summation, and bounded parallel chunk merging.
- Exact MI/MBV and core-relative spread diagnostics, with plain-English,
  domain-aware interpretation.
- A zero-dependency `mumo` API, deterministic sample data, lazy data
  connectors, device/RAM guidance, executive reports, and CLI.
- Optional NumPy/Numba, plotting, data, cloud, database, and export extras.
- R/reticulate examples and reproducible analysis stamps.

The small primary streaming formulas can process billion-row and arbitrarily
long streams provided the stream terminates and `k` fits in memory. An
infinite stream has no final population boundary. Complete exact reports include
centered order-statistic formulas and therefore retain the finite data.

## Standard statistics vs. mumo-engine

| Question | Standard statistics | mumo-engine |
| --- | --- | --- |
| Typical center? | Mean or median | P-GMA and Core Truth (P-GMCSI / CSI) |
| How wide is the distribution? | Range, variance, or standard deviation | MBV corridor between P-MPU and P-MPD |
| Are the two tails symmetric? | Often requires separate custom calculations | Compare `MPU - CSI` with `CSI - MPD` |
| Can a large input be streamed? | Depends on the selected statistic | Primary P-MPU/P-MPD/MBV use a single pass and O(k) memory |
| Does one replace the other? | No | Use together: standard metrics are reported with `compare_standard=True` |

### Reading MI, MBV, and core-relative spreads

In this API, **MI** (Mumo Index) is the `P-GMCSI`/`CSI` Core Truth reference.
**MBV** is the active risk corridor width (`P-MPU - P-MPD`):

- `MBV > MI`: the corridor is wide relative to the index—elevated dispersion,
  volatility, or tail spread.
- `MI > MBV`: the corridor is tight/compressed relative to its index level—a
  concentrated range or high baseline relative to corridor width.
- `MPU - CSI > CSI - MPD`: stronger upper expansion/skew above the core.
- `CSI - MPD > MPU - CSI`: heavier lower downside exposure/tail pull.

These are scale comparisons, not probability forecasts; interpret them in the
units and context of the input series.

## Enterprise benchmark template

Record measurements from your own hardware and representative dataset. No
benchmark values are implied by this template.

| Dataset / version | Rows | Chunk size | RAM available | Workers | Route | Elapsed | P-MPU | P-MPD | MBV | Notes |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
|  |  |  |  |  |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  |  |  |  |

## R, Node.js, REST API, and Pyodide

### R

Install Python `mumo-engine`, `reticulate`, and `ggplot2`, then source
[`examples/mumo_bridge.R`](./examples/mumo_bridge.R). It provides
`mumo_analyze()`, `mumo_formulas()`, `mumo_report()`, `mumo_compare()`, and
`mumo_plot_noisy()`.

### Node.js

The library has no native Node package. Use the local REST endpoint and send
JSON data from Node:

```javascript
const response = await fetch("http://127.0.0.1:8000/analyze", {
  method: "POST",
  headers: { "content-type": "application/json" },
  body: JSON.stringify({ data: [10, 11, 12, 14, 30], k: 1, alpha: 0.7 })
});
const analysis = await response.json();
console.log(analysis.diagnostics);
```

### REST API

Start `mumo-engine serve` on localhost. `GET /health` reports service status
and version; `POST /analyze` accepts `{"data":[...], "k":1, "alpha":0.7}` and
returns the JSON-compatible analysis, including diagnostics and audit stamp.
The development server has no authentication; do not expose it to untrusted
networks without adding suitable security controls.

### Pyodide

The formula module uses only Python's standard library and is a candidate for
browser-side Pyodide use. Install/package the pure-Python wheel in your
Pyodide environment and import `mumo`; filesystem connectors, RAM inspection,
optional accelerators, and the HTTP service are environment-dependent and are
not promised in-browser.

## Three worked problems

### 1. Demand planning: upper boundary

A planner sees demand values `[10, 12, 14, 16, 30]`, uses `k=1`, and sets
`alpha=0.6`. The upper slice mean is `30`; its remainder mean is
`(10+12+14+16)/4 = 13`. Therefore `P-MPU = 0.6*30 + 0.4*13 = 23.2`.
The lower boundary is `0.6*10 + 0.4*18 = 13.2`, so `MBV = 10`. The centered
core is `14`; the remaining mean is `17`; hence `CSI = 0.6*14 + 0.4*17 = 15.2`.
Upper and lower spreads are `8` and `2`.

```python
from mumo import analyze_all
result = analyze_all([10, 12, 14, 16, 30], k=1, alpha=0.6)
print(result.metrics["P-MPU"], result.metrics["MBV"])
print(result.diagnostics["core_spreads"])
```

### 2. Loss exposure: lower-tail pull

A monitoring series is `[0, 5, 8, 9, 10]`, with `k=1` and `alpha=0.75`.
The top remainder mean is `5.5`, giving `P-MPU = 0.75*10 + 0.25*5.5 =
8.875`. The bottom remainder mean is `8`, giving `P-MPD = 2`. Thus `MBV =
6.875`. The core is `8`, the outside mean is `6`, and `CSI = 7.5`; the upper
spread is `1.375` while the lower spread is `5.5`, indicating stronger
downside pull in this sample.

```python
from mumo import analyze_all
result = analyze_all([0, 5, 8, 9, 10], k=1, alpha=0.75)
print(result.metrics["P-MPD"], result.diagnostics["core_spreads"])
```

### 3. Sensor spike: corridor vs. baseline

A device reports `[20, 21, 22, 23, 100]`. With `k=1`, `alpha=0.5`, the top
remainder mean is `21.5`, so `P-MPU = 60.75`; the bottom remainder mean is
`36.5`, so `P-MPD = 28.25` and `MBV = 32.5`. The centered core is `22`, its
outside mean is `41`, and `CSI/MI = 31.5`. Since `MBV > MI`, the corridor is
wide relative to the index. This flags a wide range, not a diagnosis of a
hardware fault.

```python
from mumo import analyze_all
result = analyze_all([20, 21, 22, 23, 100], k=1, alpha=0.5)
print(result.diagnostics["MI_vs_MBV"])
print(result.metrics["P-MPU"], result.metrics["P-MPD"], result.metrics["MBV"])
```
