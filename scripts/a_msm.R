# Three-state multistate model for panel-observed frailty (R package msm).
#   States: 1 = not frail, 2 = frail (frailty index 0.25 or higher), 3 = dead.
#   Frailty status is known only at the interviews, so transitions between states 1 and 2 are interval-censored and may
#   occur in either direction between interviews; dates of death are taken as exact (deathexact = 3). The likelihood of a
#   death therefore allows for frailty that developed after the last interview, and missed waves simply lengthen the interval.
#   Models: M0  chewing difficulty only;
#           MA  chewing difficulty and the Model 3 covariates (age at baseline, sex, education, baseline frailty index)
#               on every transition, with intensities constant over time;
#           MB  as MA, but with age updated at every observation (current age), so that intensities change with age.
#   From MA and MB: for every death whose last interview showed no frailty, the probability that the participant had
#   become frail before dying, P12(u) q23 / (P11(u) q13 + P12(u) q23), u = time from that interview to death.
# Usage: Rscript a_msm.R MSM_LONG.csv OUT_PREFIX [models, e.g. M0,MA or M0,MA,MB]
#        writes OUT_PREFIX_hr.csv, OUT_PREFIX_unobserved.csv and OUT_PREFIX_fits.rds (fitted models, which hold the data: do not share)
suppressPackageStartupMessages(library(msm))
args <- commandArgs(trailingOnly = TRUE)
infile <- args[1]; prefix <- args[2]
which <- if (length(args) >= 3) strsplit(args[3], ",")[[1]] else c("M0", "MA", "MB")
cat("R", as.character(getRversion()), "| msm", as.character(packageVersion("msm")), "\n")

d <- read.csv(infile); d <- d[order(d$id, d$time), ]
first <- d[!duplicated(d$id), ]
d$age10c <- d$age10 - mean(first$age10); d$fi01c <- d$fi01 - mean(first$fi01)      # centered at the cohort means
d$agecur10c <- d$age10c + d$time / 10                                              # current age, updated at each observation
cat("participants", nrow(first), "| rows", nrow(d), "\n"); print(statetable.msm(state, id, data = d))
# previous observation of each row (start of the interval that the row closes)
n <- nrow(d); same <- c(FALSE, d$id[-1] == d$id[-n])
d$prev_state <- c(NA, d$state[-n]); d$prev_state[!same] <- NA
d$prev_row <- c(NA, seq_len(n - 1)); d$prev_row[!same] <- NA
ever_frail <- tapply(d$state == 2, d$id, any)

Q <- rbind(c(0, 0.03, 0.01), c(0.15, 0, 0.08), c(0, 0, 0))                         # allowed transitions with starting values
ctrl <- list(fnscale = 40000, maxit = 20000, reltol = 1e-11)
hr_rows <- list(); un_rows <- list(); fits <- list()

unobserved <- function(lab, m, covnames) {
  # deaths whose previous observed state was 1 (not frail)
  idx <- which(d$state == 3 & !is.na(d$prev_state) & d$prev_state == 1)
  p <- numeric(length(idx))
  for (k in seq_along(idx)) {
    i <- idx[k]; j <- d$prev_row[i]
    cv <- as.list(d[j, covnames, drop = FALSE])                                    # covariates in force during the interval
    P <- pmatrix.msm(m, t = d$time[i] - d$time[j], covariates = cv)
    Qm <- qmatrix.msm(m, covariates = cv, ci = "none")
    num <- P[1, 2] * Qm[2, 3]; p[k] <- num / (P[1, 1] * Qm[1, 3] + num)
  }
  never <- !ever_frail[as.character(d$id[idx])]                                    # deaths before frailty in the primary analysis
  g <- d$poor_chew[idx]
  one <- function(sel, group) data.frame(model = lab, group = group, deaths = sum(sel), expected_frail_before_death = sum(p[sel]),
                                         percent = 100 * mean(p[sel]), row.names = NULL)
  rbind(one(never, "death before observed frailty: all"), one(never & g == 0, "death before observed frailty: good-to-fair"),
        one(never & g == 1, "death before observed frailty: chewing difficulty"),
        one(!never, "death after frailty had been observed and the last interview showed no frailty"))
}
fit <- function(lab, covs, qinit = Q, do_unobserved = TRUE) {
  t0 <- Sys.time()
  m <- msm(state ~ time, subject = id, data = d, qmatrix = qinit, deathexact = 3, gen.inits = FALSE,
           covariates = covs, method = "BFGS", control = ctrl)
  secs <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  h <- hazard.msm(m)$poor_chew
  ok <- !is.null(m$covmat) && all(is.finite(diag(m$covmat)))
  cat(sprintf("\n[%s] seconds %.0f | -2logL %.3f | parameters %d | convergence code %d | covariance matrix ok %s\n",
              lab, secs, m$minus2loglik, length(m$opt$par), m$opt$convergence, ok))
  print(round(h, 3))
  hr_rows[[lab]] <<- data.frame(model = lab, transition = rownames(h), hr = h[, "HR"], lower = h[, "L"], upper = h[, "U"],
                                minus2loglik = m$minus2loglik, parameters = length(m$opt$par), convergence = m$opt$convergence,
                                covariance_ok = ok, row.names = NULL)
  write.csv(do.call(rbind, hr_rows), paste0(prefix, "_hr.csv"), row.names = FALSE)  # written after every model
  if (do_unobserved) {
    u <- unobserved(lab, m, all.vars(covs)); print(u, digits = 4)
    un_rows[[lab]] <<- u; write.csv(do.call(rbind, un_rows), paste0(prefix, "_unobserved.csv"), row.names = FALSE)
  }
  fits[[lab]] <<- m; saveRDS(fits, paste0(prefix, "_fits.rds"))
  m
}

m0 <- NULL
if ("M0" %in% which) m0 <- fit("M0", ~ poor_chew, do_unobserved = FALSE)
q1 <- Q
if (!is.null(m0)) { q1 <- unclass(qmatrix.msm(m0, covariates = list(poor_chew = 0), ci = "none")); q1[q1 < 0] <- 0 }   # starting values from M0
if ("MA" %in% which) fit("MA", ~ poor_chew + age10c + female + edu2 + edu3 + edu4 + fi01c, qinit = q1)
if ("MB" %in% which) fit("MB", ~ poor_chew + agecur10c + female + edu2 + edu3 + edu4 + fi01c, qinit = q1)
cat("\ndone\n")
