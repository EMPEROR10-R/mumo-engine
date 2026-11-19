# Changelog

## 1.1.1 — 2026-11-19

- Fixed Blind-Spot Alert scaling to use the dataset's full maximum-minus-minimum
  range, independent of input order.
- Expanded formula explanations and clarified that MPU/P-MPU and MPD/P-MPD are
  estimates, not guaranteed data ceilings or floors.

## 1.1.0 — 2026-11-19

- Added single-pass heap-based primary boundary calculations, bounded parallel
  chunk-summary merging, and optional NumPy/Numba acceleration.
- Added lazy CSV, TSV, JSONL, TXT, SQLite, Parquet, Excel, cursor, and cloud URL
  connectors with a pre-flight RAM warning.
- Added MI/MBV corridor diagnostics, `MPU - CSI` and `CSI - MPD` spreads,
  domain-aware interpretation, and reproducibility stamps.
- Added the `mumo` public namespace, guide, formula catalog, synthetic data,
  device check, benchmarks, executive reports, optional plots/exports, and CLI
  with a localhost JSON service.
- Added the R/reticulate bridge and expanded regression coverage.
- Kept the core runtime dependency-free; exact full-dataset analysis retains
  finite observations for centered order-statistic formulas.

## 1.1.0-rc.1

- Added advisor interpretation, HTML/JSON reporting, visualization/export
  adapters, and CLI commands.

## 1.1.0-beta.1

- Added the top-level `mumo` API, guides, formula listing, sample datasets, and
  device recommendations.

## 1.1.0-alpha.2

- Added streaming connectors, primary boundary diagnostics, parallel chunk
  merging, optional acceleration, and RAM preflight warnings.

## 1.1.0-alpha.1

- Completed the initial parametric formulas, self-calibration, Blind-Spot
  Alerts, and calculus/matrix extensions.
