# Fine-Gray model with cmprsk::crr, as a check of the two Python implementations (a_fg.py).
# Usage: Rscript fg_cmprsk.R FG_EXPORT.csv OUT.csv
suppressMessages(library(cmprsk)); library(survival)
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(if (length(args)) args[1] else "work/fg_export.csv")
X <- as.matrix(d[, c("poor_chew","age10","female","edu2","edu3","edu4","fi01")])
f <- crr(d$time, d$event, X, failcode = 1, cencode = 0)
s <- summary(f)
print(s$coef)
cat(sprintf("COEF %.5f SE %.4f SHR %.2f (%.2f-%.2f)\n", f$coef[1], sqrt(f$var[1,1]),
    exp(f$coef[1]), exp(f$coef[1]-1.96*sqrt(f$var[1,1])), exp(f$coef[1]+1.96*sqrt(f$var[1,1]))))
# crude cumulative incidence by group at 16 and 18 years
ci <- cuminc(d$time, d$event, d$poor_chew, cencode = 0)
print(timepoints(ci, c(16, 18))$est)
if (length(args) >= 2) write.csv(data.frame(coef = round(f$coef[1], 5), se = round(sqrt(f$var[1, 1]), 4), shr = round(exp(f$coef[1]), 2),
  lower = round(exp(f$coef[1] - 1.96 * sqrt(f$var[1, 1])), 2), upper = round(exp(f$coef[1] + 1.96 * sqrt(f$var[1, 1])), 2)), args[2], row.names = FALSE)
