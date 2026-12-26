# Changelog

## 2.0.0 — 2026-12-26

- Added public basic `calculate_mpu`, `calculate_mpd` and `calculate_gma`
  functions with default `k=1`.
- Renamed the displayed GMA label from `GMA-k` to `GMA`; retained
  `calculate_gma_k(data,k)` as a compatible alias.
- Changed P-GMA from `beta*P-MPU+(1-beta)*P-MPD` to
  `(P-MPU+P-MPD)/2`. MAEI changes because it uses P-GMA. Only P-GMA and
  MAEI results can change in 2.0.0.
- Kept the alpha argument, with `p=2*alpha`, and kept current default k,
  alpha and gamma rules for P formulas.
- `beta` is accepted for compatibility and warns only when supplied; it
  affects no 2.0.0 formula.
- Added formula parameters and MAEI/MCHI calculation steps to reports.
- Extended comparison reports with values, differences, everyday language,
  statistician notes and optional fixed-seed bootstrap/one-added-extreme
  stability evidence.
- Added credibility language to docs, CLI, GUI and reports.
- Added interactive alpha prompts to `mumo-engine analyze` and
  `mumo-framework`. Enter uses the data-derived alpha; invalid input retries.
  JSON and non-terminal execution never prompts.
- Fixed `_chunk_summary` division by zero for chunks with <= k values.
- Corrected the Mumo Index (`MI`) terminology: `MI` is basic `MPU-MPD`,
  while `MBV` is parametric `P-MPU-P-MPD`; `CSI` is the basic/root value used
  by `P-GMCSI`.
- Added `docs/index.md` and updated the R bridge and examples.

## Unreleased

- Inverted-corridor warnings in rolling, grid, matrix and parallel tools.
- `boundary_grid` accepts arrays, ranges and generators; NumPy integers accepted for `k`.
- `routing` now reports `sorted`; `[all]` includes `xlrd`; README claims corrected.

## 1.2.0 — 2026-12-01

- Corrected P-MBTS to `alpha*H + (1-alpha)*Q`, where
  `H=(T+-T-)/2` and `Q` is the mean of values outside both k-slices.
  It now reduces to MBTS for `k=1, alpha=0.5`.
- Corrected P-GMCSI to use a symmetric central core when `n-k` is odd.
- Added MBV corridor admissibility diagnostics and `CorridorInversionWarning`.
- Added corridor ratio, asymmetry index, exact exposure integrals,
  `RollingMumo`, `boundary_grid`, data-derived defaults and streaming executor
  options.
- Replaced the old MI/MBV decision interpretation with CR/AI diagnostics; kept
  `MI_vs_MBV` only as deprecated metadata.
- Moved connectors, advisor, visualization and export helpers into the `mumo`
  package.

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
