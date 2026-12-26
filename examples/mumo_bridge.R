.mumo_env <- new.env(parent = emptyenv())

get_mumo <- function() {
  if (!exists("module", envir = .mumo_env, inherits = FALSE)) {
    if (!requireNamespace("reticulate", quietly = TRUE)) {
      stop("Install the R package 'reticulate' to use mumo_bridge.R.")
    }
    tryCatch(
      assign("module", reticulate::import("mumo", convert = TRUE),
             envir = .mumo_env),
      error = function(e) {
        stop("Python package 'mumo-engine' is missing. Install it in the Python environment selected by reticulate.")
      }
    )
  }
  get("module", envir = .mumo_env)
}

validate_mumo_x <- function(x) {
  values <- as.numeric(x)
  if (any(is.na(values) | is.nan(values) | is.infinite(values))) {
    stop("x contains NA, NaN or Inf; all values must be finite.")
  }
  values
}

mumo_analyze <- function(x, k = NULL, alpha = NULL, beta = NULL, gamma = NULL) {
  arguments <- list(validate_mumo_x(x))
  if (!is.null(k)) arguments$k <- as.integer(k)
  if (!is.null(alpha)) arguments$alpha <- as.numeric(alpha)
  if (!is.null(beta)) arguments$beta <- as.numeric(beta)
  if (!is.null(gamma)) arguments$gamma <- as.numeric(gamma)
  do.call(get_mumo()$analyze_all, arguments)
}

mumo_mpu <- function(x, k = 1L) {
  get_mumo()$calculate_mpu(validate_mumo_x(x), k = as.integer(k))
}

mumo_mpd <- function(x, k = 1L) {
  get_mumo()$calculate_mpd(validate_mumo_x(x), k = as.integer(k))
}

mumo_gma <- function(x, k = 1L) {
  get_mumo()$calculate_gma(validate_mumo_x(x), k = as.integer(k))
}

mumo_p_gma <- function(x, k = NULL, alpha = NULL) {
  arguments <- list(validate_mumo_x(x))
  if (!is.null(k)) arguments$k <- as.integer(k)
  if (!is.null(alpha)) arguments$alpha <- as.numeric(alpha)
  do.call(get_mumo()$calculate_p_gma, arguments)
}

mumo_formulas <- function() {
  get_mumo()$list_formulas()
}

mumo_report <- function(x, path = "mumo-report.html", ...) {
  result <- mumo_analyze(x, ...)
  result$to_html_report(path)
  invisible(path)
}

mumo_compare <- function(x, y, ...) {
  validate_mumo_x(x)
  validate_mumo_x(y)
  left <- mumo_analyze(x, ...)
  right <- mumo_analyze(y, ...)
  list(
    left = left,
    right = right,
    mbv_difference = left$metrics[["MBV"]] - right$metrics[["MBV"]],
    mi_difference = left$metrics[["MI"]] - right$metrics[["MI"]],
    corridor_ratio_difference =
      left$diagnostics$corridor$corridor_ratio -
      right$diagnostics$corridor$corridor_ratio,
    asymmetry_difference =
      left$diagnostics$asymmetry$index -
      right$diagnostics$asymmetry$index
  )
}

mumo_plot_noisy <- function(seed = 2026L, rows = 500L, windows = 10L) {
  if (!requireNamespace("ggplot2", quietly = TRUE)) {
    stop("Install ggplot2 to run this example.")
  }
  set.seed(seed)
  values <- 100 + seq_len(rows) * 0.015 + stats::rnorm(rows, sd = 1.8)
  groups <- split(values, cut(seq_along(values), breaks = windows, labels = FALSE))
  summaries <- lapply(seq_along(groups), function(index) {
    result <- mumo_analyze(groups[[index]])
    metrics <- result$metrics
    data.frame(
      window = index,
      MPU = metrics[["P-MPU"]],
      MPD = metrics[["P-MPD"]],
      CSI = metrics[["CSI"]],
      upper_spread = result$diagnostics$core_spreads$MPU_minus_CSI,
      lower_spread = result$diagnostics$core_spreads$CSI_minus_MPD
    )
  })
  plot_data <- do.call(rbind, summaries)
  ggplot2::ggplot(plot_data, ggplot2::aes(x = window)) +
    ggplot2::geom_ribbon(
      ggplot2::aes(ymin = MPD, ymax = MPU),
      fill = "#4c78a8",
      alpha = 0.18
    ) +
    ggplot2::geom_line(ggplot2::aes(y = MPU, color = "MPU")) +
    ggplot2::geom_line(ggplot2::aes(y = MPD, color = "MPD")) +
    ggplot2::geom_line(ggplot2::aes(y = CSI, color = "CSI")) +
    ggplot2::geom_line(ggplot2::aes(y = upper_spread, color = "MPU - CSI")) +
    ggplot2::geom_line(ggplot2::aes(y = lower_spread, color = "CSI - MPD")) +
    ggplot2::labs(
      title = "Mumo bounds and core spreads over noisy R data",
      x = "Window",
      y = "Value",
      color = "Series"
    ) +
    ggplot2::theme_minimal()
}
