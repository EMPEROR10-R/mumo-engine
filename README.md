# mumo-engine

**mumo-engine** is a Python library for tail-aware location and spread statistics:
parametric boundary means, a central "Core Truth" index, risk-corridor measures and
simple time-series tools. The core is pure Python with no dependencies.

> **Status: Beta (1.2.0).** The formulas are original heuristics designed by the
> project author; the implementation was developed with assistance from GitHub
> Copilot. They are summary statistics, not forecasting models. See
> [Limitations](#limitations-and-intended-use) before using them for decisions.

## Install

```shell
python -m pip install mumo-engine
python -m pip install "mumo-engine[fast]"   # optional NumPy / Numba
python -m pip install "mumo-engine[all]"    # every optional extra
```

## Quick start

```python
import mumo

data = [12.0, 15.2, 11.8, 45.0, 14.1, 13.9, 10.5]
result = mumo.analyze_all(data, k=2, alpha=0.7, compare_standard=True)

print(result.metrics["P-MPU"], result.metrics["P-MPD"], result.metrics["MBV"])
print(result.diagnostics["corridor"])      # width, ratio and admissibility
print(result.diagnostics["asymmetry"])     # upper versus lower pull
print(result.blind_spot_alerts)            # mean versus robust centres
print(result.executive_summary())
```

## Notation

Sort the data: `x(1) <= ... <= x(n)`. For a slice size `k` (with `1 <= k < n`):

| Symbol | Meaning |
| --- | --- |
| `T+` / `T-` | mean of the top `k` / bottom `k` values |
| `R+` | mean of everything **except** the top `k` |
| `R-` | mean of everything **except** the bottom `k` |
| `mu` | arithmetic mean |
| `D` | tail span, `T+ - T-` |
| `alpha`, `beta`, `gamma` | weights in `[0, 1]` |

## Active formulas

| Formula | Definition |
| --- | --- |
| **P-MPU** | `alpha*T+ + (1-alpha)*R+` |
| **P-MPD** | `alpha*T- + (1-alpha)*R-` |
| **P-GMA** | `beta*P-MPU + (1-beta)*P-MPD` |
| **GMA-k** | `(T+ + R+ + T- + R-) / 4` |
| **MBV** | `P-MPU - P-MPD` (signed; see admissibility below) |
| **P-GMCSI** (Core Truth, `MI`, `CSI`) | `alpha*C + (1-alpha)*O`, where `C` is the mean of the central `k` values and `O` the mean of the other `n-k` |
| **MAEI** | `gamma*P-GMA + (1-gamma)*P-GMCSI` |
| **MBTS** | `((x(n)-x(1))/2 + mean of interior values) / 2` |
| **P-MBTS** | `alpha*H + (1-alpha)*Q`, with `H=(T+ - T-)/2`, `Q` = mean after removing both `k`-slices (`2k < n`) |
| **MCHI** | `gamma*P-MBTS + (1-gamma)*P-GMCSI` |

**Core definition.** Let `m = n-k`. If `m` is even the core is the `k` consecutive
sorted values centred on the middle. If `m` is odd, `C` is the average of the two
nearest windows, which keeps the index reflection-symmetric.

**Reductions.** `P-MPU(k=1, alpha=0.5)` is the original MPU, `P-MPD(k=1, alpha=0.5)`
is MPD, `P-GMA(alpha=0.5, beta=0.5)` is GMA-k, and with `k=1` it is the original MA.
The foundational formulas are therefore still available through the parametric API.

### The tilt form (how to think about `alpha`)

Each parametric index is the mean tilted toward a focus slice:

```
P-MPU   = mu + (alpha - k/n) * (T+ - R+)
P-MPD   = mu + (alpha - k/n) * (T- - R-)
P-GMCSI = mu + (alpha - k/n) * (C  - O )
```

- At **`alpha = k/n`** the focus slice gets exactly its natural share and every one of
  these equals the arithmetic mean.
- `alpha - k/n` is the *excess* weight on the focus slice.
- Because `2k < n`, the default `alpha = 0.5` is always above `k/n`.

### MBV: width, and when it is valid

```
MBV = D * (alpha*n - k) / (n - k)
```

MBV is the tail span `D` times a known constant, in the data's own units.

- **MBV is a valid width only if `alpha >= k/n`.** Below that, the "floor" lies above
  the "ceiling" and MBV is negative. The library still returns the signed value, but
  it emits a `CorridorInversionWarning` and sets
  `diagnostics["corridor"]["admissible"] = False`. Use `strict=True` to raise instead.
- For admissible `alpha`: `0 <= MBV <= range`.
- MBV complements the standard deviation; it does not replace it. (Variance is the
  squared-unit quantity; the standard deviation is in data units, like MBV.)

## Diagnostics (shift- and scale-invariant)

| Name | Definition | Reading |
| --- | --- | --- |
| **Corridor Ratio (CR)** | `MBV / range`, in `[0, 1]` | share of the observed range occupied by the corridor |
| **Asymmetry Index (AI)** | `(P-MPU + P-MPD - 2*CSI) / (2*range)`, in `[-1, 1]` | `> 0` upside expansion, `< 0` downside pull |
| **Core spreads** | `P-MPU - CSI` and `CSI - P-MPD` | the two sides that AI compares |

```python
import mumo
r = mumo.analyze_all([10, 12, 14, 16, 30], k=1, alpha=0.6)
print(r.diagnostics["corridor"]["corridor_ratio"])   # 0.5
print(r.diagnostics["asymmetry"]["index"])            # 0.15
```

> The old "`MBV > MI`" comparison is deprecated. MBV is a width and MI is a level, so
> adding a constant to every value flips the verdict without any change in shape.
> `diagnostics["MI_vs_MBV"]` is still present in 1.2.0 with `"deprecated": true` and
> will be removed in a later release.

### Blind-Spot Alerts

With `compare_standard=True`, the library returns the mean, median and population
standard deviation. A Blind-Spot Alert is raised when the **mean differs from the
median, or from the Core Truth, by more than `alert_tolerance` of the range** (default
10%). Comparing the mean with P-MPU or P-MPD is no longer used: for `alpha > k/n` those
exceed the mean by construction.

Default traffic light: **RED** on any alert; **AMBER** for an inverted corridor or
`|AI| > 0.2`; otherwise **GREEN**. The thresholds are conventions, not statistical
truths.

## Self-calibration

`autotune_parameters(data, fraction=0.05, wide_fraction=0.25, gamma=None,
mbv_baseline=None)` derives:

- `k = min((n-1)//2, max(1, floor(fraction*n)))`
- `q = min(n//2, max(2*k, ceil(wide_fraction*n)))`
- `h = D(q)/D(k)` when `q > k` and `D(k) > 0`, otherwise `0.5`
- `alpha = k/n + (1-k/n)*h`
- `beta = (T+ - mu)/(T+ - T-)`, or `0.5` for constant slices
- `gamma = h`, unless an explicit gamma is supplied

Every output is scale/shift invariant. `mbv_baseline` is retained only for backward
compatibility and emits `DeprecationWarning`; it is ignored.

## Streaming, speed and memory

- Sized inputs: the data are sorted once and every index is read from prefix sums.
- Single-pass streams: `calculate_p_mpu`, `calculate_p_mpd` and `calculate_mbv` use
  bounded heaps (`O(k)` memory) and an exact running sum of the remainder.
- `calculate_boundary_metrics_parallel(chunks, k, alpha)` merges per-chunk summaries
  exactly. (Pure-Python threads do not run in parallel; use the `fast` extra or process
  workers for large chunks.)
- `fast=True` enables a NumPy path, and Numba when installed.
- Exact reports that include the core and tension indices need the middle of the
  sorted data, so they keep the finite dataset in memory.
- No benchmark numbers are published yet. Use `mumo-engine benchmark` on your own
  hardware (the table below is a template).

| Dataset / version | Rows | Route | Elapsed | Notes |
| --- | ---: | --- | ---: | --- |
|  |  |  |  |  |

## Time-series and batch tools

- `RollingMumo(window, k, alpha)`: updates P-MPU, P-MPD, MBV and CR as values arrive.
- `risk_velocity(values, times=None)` and `risk_acceleration(values, times=None)`:
  finite differences of a rolling statistic (smooth first; windows overlap). Use CR to
  compare series on different scales. Flag *sustained expansion* only when velocity and
  acceleration are both positive for several consecutive windows. This is an
  early-warning heuristic, not a forecast.
- `shortfall_exposure(floors, observations, times=None)`: exact time integral of
  `max(0, floor - observation)`. `excess_exposure(ceilings, observations, times=None)`
  integrates `max(0, observation - ceiling)`. `cumulative_exposure(...)` is the signed
  net value, in which gains offset losses.
- `boundary_matrix(rows, k, alpha)`: `(P-MPU, P-MPD, MBV)` for each row.
- `boundary_grid(series, parameter_sets)`: evaluate many `(k, alpha, beta, gamma)`
  settings on many series (sort once per series, `O(1)` per setting).
- `matrix_multiply` is a generic matrix product, not a Mumo operation, and is
  deprecated.

## Data connectors

`connect_data(source, column=None, chunk_size=100_000, as_float=False)` lazily streams
values from CSV, TSV, JSONL, TXT, SQLite, Parquet, Excel, DB-API cursors, and
HTTP(S), S3 or GCS URLs. Without `as_float=True`, CSV and text values arrive as strings;
convert them before calculating. With `as_float=True`, use
`on_invalid="raise" | "skip"`. Remote requests have a timeout. `.json` files are
loaded whole (not streamed). Install `mumo-engine[data]`, `[cloud]` or `[db]` as
needed.

The RAM guard estimates working memory as four times the local file size and warns when
that is large relative to available memory. It is a heuristic, not a guarantee.

## Reports, CLI and local service

```shell
mumo-engine guide
mumo-engine formulas
mumo-engine analyze --data "10, 11, 12, 14, 30" --json
mumo-engine benchmark --rows 100000
mumo-engine serve --host 127.0.0.1 --port 8000
```

Reports: `result.executive_summary()`, `result.to_json()`, `result.to_html_report(path)`,
`mumo.plot_analysis(result)`, `mumo.to_excel(result, path)` and `mumo.to_pdf(result, path)`
(the last three need the `plot` / `export` extras). Every report carries an audit
stamp (data hash, row count, versions, UTC time).

The local service offers `GET /health` and `POST /analyze` (`{"data": [...], "k": 1,
"alpha": 0.7}`). It rejects non-finite numbers and oversized bodies, binds to localhost
by default and has **no authentication**; do not expose it to untrusted networks.

## R, Node.js and Pyodide

- **R:** install Python `mumo-engine`, `reticulate` and `ggplot2`, then source
  `examples/mumo_bridge.R` (`mumo_analyze`, `mumo_formulas`, `mumo_report`,
  `mumo_compare`, `mumo_plot_noisy`).
- **Node.js:** no native package; call the local REST endpoint with `fetch`.
- **Pyodide:** the formula module uses only the standard library and is a candidate for
  browser use; connectors, RAM inspection, accelerators and the HTTP service are not
  promised in-browser.

## Worked examples (verified)

`up = P-MPU - CSI`, `low = CSI - P-MPD`.

| # | Data | k | alpha | P-MPU | P-MPD | MBV | CSI | up | low | CR | AI |
| --- | --- | :-: | :-: | --: | --: | --: | --: | --: | --: | --: | --: |
| 1 | 10, 12, 14, 16, 30 | 1 | 0.6 | 23.2 | 13.2 | 10 | 15.2 | 8 | 2 | 0.500 | +0.150 |
| 2 | 0, 5, 8, 9, 10 | 1 | 0.75 | 8.875 | 2 | 6.875 | 7.5 | 1.375 | 5.5 | 0.6875 | -0.206 |
| 3 | 20, 21, 22, 23, 100 | 1 | 0.5 | 60.75 | 30.75 | 30 | 31.5 | 29.25 | 0.75 | 0.375 | +0.178 |

**Example 3 in detail** (sensor spike). Top slice 100; the other four average 21.5, so
`P-MPU = 0.5*100 + 0.5*21.5 = 60.75`. Bottom slice 20; the other four average
`(21+22+23+100)/4 = 41.5`, so `P-MPD = 0.5*20 + 0.5*41.5 = 30.75` and `MBV = 30`. The
core is 22 and the other four average 41, so `CSI = 31.5`. Identity check:
`D = 80` and `80 * (0.5*5 - 1)/(5 - 1) = 30`. The corridor spans 37.5% of the range and
the upper side dominates. (Releases up to 1.1.0 documented a remainder mean of 36.5
here, which was a documentation error; the 1.1.0 code was not affected.)

## Limitations and intended use

- These are descriptive statistics built from order statistics. MBV is a tail-span
  scale measure; it is not a confidence interval, a probability or a forecast.
- Each point's influence on P-MPU or P-MPD is bounded by `alpha/k`, so choose `k`
  larger than the number of corrupted points you expect. Outliers are limited, not
  eliminated.
- P-MBTS and MCHI mix a width and a location, so they are not shift-equivariant. Use
  them to follow one series, not to compare datasets on different levels.
- Alerts and traffic lights are configurable conventions. Validate any operational
  rule on your own labelled data before relying on it.
- Related, established ideas: expected shortfall (the bottom-`k` mean), trimmed and
  winsorised means, and L-estimators in general.

## What's new in 1.2.0

**Mathematical corrections**

- MBV admissibility (`alpha >= k/n`) and the exact identity `MBV = D*(alpha*n-k)/(n-k)`.
- New tilt form; neutral weight `alpha = k/n`.
- **P-MBTS now uses `alpha*H + (1-alpha)*Q`**, so it reduces to MBTS at `k=1, alpha=0.5`.
  Its values differ from 1.1.0.
- **P-GMCSI uses a symmetric core when `n-k` is odd.** Values differ from 1.1.0 in that
  case.
- Blind-Spot Alerts now compare the mean with the median and Core Truth.
- "MI vs MBV" is deprecated in favour of CR and AI.
- Autotune: new `beta` rule, policy `alpha`, bounded `k`.
- Exposure split into shortfall, excess and net volumes.

**Additions:** `corridor_ratio`, `asymmetry_index`, `alpha_floor`, `RollingMumo`,
`shortfall_exposure`, `excess_exposure`, `boundary_grid`, `as_float` connector option.

**Packaging:** helper modules now live inside the `mumo` package (`mumo.connectors`,
`mumo.advisor`, `mumo.visualize`, `mumo.export`); the generic top-level module names
(`connectors`, `advisor`, `visualize`, `export`) are removed.

## Tests, citation and license

```shell
python -m pip install "mumo-engine[test]"
python -m pytest
```

Cite with `CITATION.cff`. License: MIT (see [LICENSE](./LICENSE)).
