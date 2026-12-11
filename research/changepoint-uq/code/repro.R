# Minimal reproduction: (1) fvarseg README example, (2) fvar.seg and WBSIP.cov on the four cases.
# Usage: Rscript repro.R <scratchpad>
args <- commandArgs(TRUE); root <- if (length(args)) args[1] else ".."
suppressMessages(library(fvarseg))
cp_src <- file.path(root, "changepoints_src/R")
source(file.path(cp_src, "HD_covariance.R")); source(file.path(cp_src, "general_functions.R"))
# thresholdBS() needs data.tree (unavailable: CRAN blocked) only to build a display tree; its pruning rule is
# "drop a node with Dval <= tau and all its descendants". Same rule, reimplemented:
prune_bs <- function(obj, tau) {
  o <- order(obj$Level); S <- obj$S[o]; V <- obj$Dval[o]; Lv <- obj$Level[o]; P <- obj$Parent[, o, drop = FALSE]
  keep <- logical(length(S))
  for (i in seq_along(S)) {
    if (Lv[i] == 1) { keep[i] <- V[i] > tau; next }
    par <- which(Lv == Lv[i] - 1 & P[1, ] <= P[2, i] & P[2, ] >= P[2, i])[1]   # same parent lookup as thresholdBS
    keep[i] <- V[i] > tau && !is.na(par) && keep[par]
  }
  sort(S[keep])
}
options(mc.cores = 3)

if (Sys.getenv("SKIP_README") == "") {
cat("== (1) fvarseg README example: sim.data(n=2000,p=100,q=2,d=1, cp.common=1:3/4, cp.idio=c(3,5)/8, seed=123)\n")
t0 <- Sys.time()
out <- sim.data(n = 2000, p = 100, q = 2, d = 1, cp.common = 1:3/4, den.common = .5,
                type.common = 'ma', cp.idio = c(3, 5)/8, seed = 123)
fs <- fvar.seg(out$x, q = NULL, d = 1)
cat("true common cps:", out$cp.common, " estimated:", fs$common.out$est.cp[, 1], "\n")
cat("true idio cps:  ", out$cp.idio, " estimated:", fs$idio.out$est.cp[, 1], "\n")
cat("runtime (s):", round(as.numeric(difftime(Sys.time(), t0, units = "secs")), 1), "\n\n")
}

cat("== (2) Four cases (one replicate each, 'detectable' scale; true residual-correlation breaks:",
    "case1 none; case2 none (factor vol x2.5 at 1500); case3 at 1500; case4 at 1000 and 2000)\n")
set.seed(2026)
for (cs in 1:4) {
  X  <- as.matrix(read.csv(file.path(root, sprintf("data/case%d_returns.csv", cs)), header = FALSE))
  Rk <- as.matrix(read.csv(file.path(root, sprintf("data/case%d_resid_knownB.csv", cs)), header = FALSE))
  t0 <- Sys.time()
  f <- fvar.seg(t(X), q = NULL, d = 1)
  tf <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  run_wbsip <- function(Y) {           # Y: n x p ; odd/even split gives X and an independent copy X'
    Y <- scale(Y)                       # standardise columns so the change is (approximately) a correlation change
    odd <- seq(1, nrow(Y) - 1, 2)
    Xa <- t(Y[odd, ]); Xb <- t(Y[odd + 1, ])
    iv <- WBS.intervals(M = 60, lower = 1, upper = ncol(Xa))
    tmp <- WBSIP.cov(Xa, Xb, 1, ncol(Xa), iv$Alpha, iv$Beta, delta = 25)
    tau <- sqrt(ncol(Y) * log(ncol(Xa))) * 1.5   # threshold used in the package example
    cps <- if (is.null(tmp$S)) integer(0) else prune_bs(tmp, tau)
    2 * cps                              # back to the daily time index
  }
  t0 <- Sys.time(); w_raw <- run_wbsip(X); w_res <- run_wbsip(Rk)
  tw <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  cat(sprintf("case %d | fvar.seg common: [%s] idio: [%s] (%.0fs) | WBSIP.cov raw: [%s] residuals(known B): [%s] (%.0fs)\n",
      cs, paste(f$common.out$est.cp[, 1], collapse = ","), paste(f$idio.out$est.cp[, 1], collapse = ","), tf,
      paste(w_raw, collapse = ","), paste(w_res, collapse = ","), tw))
}
