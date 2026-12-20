# Random-forest feature selection with R packages, called by benchmarks/methods.py.
#
#   Rscript benchmarks/r_select.R <spec.json> <out.json>
#
# The spec names a Parquet table holding the training rows only (features V1..Vp in the original
# column order, labels in `.y`), the method, its parameters, the seed and the number of cores.
# The output lists the selected columns as 1-based positions and the elapsed seconds of the
# selection call (reading the table and loading packages excluded). VSURF writes its output after
# every step, so a run stopped by the time cap still shows how far it got.
suppressPackageStartupMessages({
  library(jsonlite)
  library(arrow)
})
args <- commandArgs(trailingOnly = TRUE)
spec <- fromJSON(args[[1]])
out_path <- args[[2]]
p <- spec$params
cores <- as.integer(spec$n_jobs)

frame <- as.data.frame(read_parquet(spec$data))
y <- factor(frame[[".y"]])
frame[[".y"]] <- NULL
if (spec$method == "vsurf") {
  # VSURF runs its forests in forked processes. With R's default generator each fork seeds itself
  # from the clock, so a run could not be reproduced; L'Ecuyer streams derive from the seed (and
  # depend on the number of cores).
  RNGkind("L'Ecuyer-CMRG")
}
set.seed(spec$seed)

positions <- function(names) as.integer(sub("^V", "", names))
elapsed <- function(t0) as.numeric(proc.time()[["elapsed"]] - t0)
param <- function(name, default) if (is.null(p[[name]])) default else p[[name]]
write_out <- function(result) {
  result$r_version <- R.version.string
  tmp <- paste0(out_path, ".tmp")
  write_json(result, tmp, auto_unbox = TRUE, digits = NA, null = "null", na = "null")
  file.rename(tmp, out_path)
}
t0 <- proc.time()[["elapsed"]]

if (spec$method == "varselrf") {
  suppressPackageStartupMessages(library(varSelRF))
  # Package defaults: ntree 5000, then 2000 per step, 20% dropped per step, c.sd = 1.
  # tree_fraction scales both forest sizes (e.g. 0.1: 500 and 200 trees)
  f <- param("tree_fraction", 1)
  fit <- varSelRF(as.matrix(frame), y, ntree = round(5000 * f), ntreeIterat = round(2000 * f),
                  returnFirstForest = FALSE)
  h <- fit$selec.history
  write_out(list(
    selected = I(positions(fit$selected.vars)), r_seconds = elapsed(t0), complete = TRUE,
    package_version = as.character(packageVersion("varSelRF")),
    n_steps = nrow(h), best_oob_error = min(h$OOB)
  ))
} else if (spec$method == "vsurf") {
  suppressPackageStartupMessages(library(VSURF))
  # The three calls VSURF() makes, with VSURF()'s own defaults, so each step can be saved.
  impl <- param("RFimplem", "randomForest")
  result <- list(
    selected = I(integer()), complete = FALSE, RFimplem = impl,
    package_version = as.character(packageVersion("VSURF"))
  )
  common <- list(x = frame, y = y, RFimplem = impl, parallel = TRUE, ncores = cores,
                 verbose = FALSE)
  mtry <- max(floor(ncol(frame) / 3), 1)
  f <- param("tree_fraction", 1) # scales the three forest sizes (0.1: 50, 10 and 10 trees)
  # ranger grows the large forests of the first step with threads, which share the table; the many
  # small forests of the second step run in forked processes with either engine.
  first_step <- if (impl == "ranger") "ranger" else "FORK"
  thres <- do.call(VSURF_thres, c(common, list(
    ntree.thres = max(round(500 * f), 1), mtry = mtry, nfor.thres = 20, nmin = 1, clusterType = first_step)))
  result$threshold_set <- I(as.integer(thres$varselect.thres))
  result$seconds_threshold <- elapsed(t0)
  write_out(result)
  t1 <- proc.time()[["elapsed"]]
  interp <- do.call(VSURF_interp, c(common, list(
    ntree.interp = max(round(100 * f), 1), vars = thres$varselect.thres, nfor.interp = 10, nsd = 1,
    clusterType = "FORK")))
  result$interpretation_set <- I(as.integer(interp$varselect.interp))
  result$seconds_interpretation <- elapsed(t1)
  write_out(result)
  t2 <- proc.time()[["elapsed"]]
  pred <- do.call(VSURF_pred, c(common, list(
    ntree.pred = max(round(100 * f), 1), err.interp = interp$err.interp, varselect.interp = interp$varselect.interp,
    nfor.pred = 10, nmj = 1)))
  result$selected <- I(as.integer(pred$varselect.pred))
  result$seconds_prediction <- elapsed(t2)
  result$r_seconds <- elapsed(t0)
  result$complete <- TRUE
  write_out(result)
} else if (spec$method == "vita") {
  suppressPackageStartupMessages(library(ranger))
  frame$.y <- y
  forest <- holdoutRF(
    data = frame, dependent.variable.name = ".y", num.trees = param("num_trees", 5000),
    num.threads = cores, seed = spec$seed + 1
  )
  pv <- importance_pvalues(forest, method = "janitza")
  alpha <- param("alpha", 0.05)
  write_out(list(
    selected = I(unname(which(pv[, "pvalue"] < alpha))), r_seconds = elapsed(t0), complete = TRUE,
    p0_set = I(unname(which(pv[, "pvalue"] == 0))), alpha = alpha,
    n_negative_importance = sum(pv[, "importance"] < 0),
    package_version = as.character(packageVersion("ranger"))
  ))
} else if (spec$method == "rrf") {
  suppressPackageStartupMessages(library(RRF))
  fit <- RRF(as.matrix(frame), y) # package defaults: flagReg = 1, coefReg = 0.8, ntree = 500
  write_out(list(
    selected = I(as.integer(fit$feaSet)), r_seconds = elapsed(t0), complete = TRUE,
    package_version = as.character(packageVersion("RRF"))
  ))
} else {
  stop("unknown method ", spec$method)
}
