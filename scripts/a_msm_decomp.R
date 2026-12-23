# For the deaths before observed frailty, the model-based percentage preceded by unobserved frailty
# (from the fits of a_msm.R), with the observed covariates and with chewing ability set to good-to-fair or to difficulty,
# the other covariates unchanged. Usage: Rscript a_msm_decomp.R MSM_LONG.csv FITS.rds OUT.csv
suppressPackageStartupMessages(library(msm))
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1]); d <- d[order(d$id, d$time), ]
first <- d[!duplicated(d$id), ]
d$age10c <- d$age10 - mean(first$age10); d$fi01c <- d$fi01 - mean(first$fi01); d$agecur10c <- d$age10c + d$time / 10
n <- nrow(d); same <- c(FALSE, d$id[-1] == d$id[-n])
d$prev_state <- c(NA, d$state[-n]); d$prev_state[!same] <- NA
d$prev_row <- c(NA, seq_len(n - 1)); d$prev_row[!same] <- NA
ever_frail <- tapply(d$state == 2, d$id, any)
fits <- readRDS(args[2])
idx <- which(d$state == 3 & !is.na(d$prev_state) & d$prev_state == 1)
idx <- idx[!ever_frail[as.character(d$id[idx])]]                 # deaths before observed frailty
cat("deaths before observed frailty:", length(idx), "\n")
pfrail <- function(m, covn, set = NULL) sapply(idx, function(i) {
  j <- d$prev_row[i]; cv <- as.list(d[j, covn, drop = FALSE]); if (!is.null(set)) cv$poor_chew <- set
  P <- pmatrix.msm(m, t = d$time[i] - d$time[j], covariates = cv); Q <- qmatrix.msm(m, covariates = cv, ci = "none")
  P[1, 2] * Q[2, 3] / (P[1, 1] * Q[1, 3] + P[1, 2] * Q[2, 3]) })
g <- d$poor_chew[idx]
res <- list()
for (lab in intersect(c("MA", "MB"), names(fits))) {
  m <- fits[[lab]]; covn <- all.vars(m$covariates)
  obs <- pfrail(m, covn); as0 <- pfrail(m, covn, 0); as1 <- pfrail(m, covn, 1)
  cat(sprintf("\n[%s] percent of deaths before observed frailty preceded by unobserved frailty\n", lab))
  cat(sprintf("  observed covariates:            good-to-fair %.1f | chewing difficulty %.1f | all %.1f\n", 100*mean(obs[g==0]), 100*mean(obs[g==1]), 100*mean(obs)))
  cat(sprintf("  chewing set to good-to-fair:    good-to-fair %.1f | chewing difficulty %.1f\n", 100*mean(as0[g==0]), 100*mean(as0[g==1])))
  cat(sprintf("  chewing set to difficulty:      good-to-fair %.1f | chewing difficulty %.1f\n", 100*mean(as1[g==0]), 100*mean(as1[g==1])))
  res[[lab]] <- data.frame(model = lab, covariates = c("observed", "observed", "observed", "chewing set to good-to-fair", "chewing set to difficulty"),
                           group = c("all", "good-to-fair", "chewing difficulty", "chewing difficulty", "good-to-fair"),
                           deaths = c(length(g), sum(g == 0), sum(g == 1), sum(g == 1), sum(g == 0)),
                           percent = 100 * c(mean(obs), mean(obs[g == 0]), mean(obs[g == 1]), mean(as0[g == 1]), mean(as1[g == 0])))
}
write.csv(do.call(rbind, res), args[3], row.names = FALSE)
