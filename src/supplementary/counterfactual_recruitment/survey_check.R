# Linearized ratio estimator clustered by study section (R package survey), as a cross-check of the resampling intervals. Reads the coded table only.
suppressPackageStartupMessages(library(survey))
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1])
d$d_dt <- d$dt_all_loss - d$rb_k10
d$d_t1 <- d$t1_k10 - d$rb_k10
d$d_t2 <- d$t2 - d$rb_k10
d$d_21 <- d$t2 - d$t1_k10
for (k in c(1, 3, 5, 20, 50)) d[[paste0("d_k", k)]] <- d[[paste0("t1_k", k)]] - d[[paste0("rb_k", k)]]
d$d_r01 <- d$t1_r01 - d$rb_r01
d$d_nocopi <- d$t1_nocopi - d$rb_nocopi
des <- svydesign(ids = ~cluster, weights = ~1, data = d)
df <- degf(des)
one <- function(v) {
  r <- svyratio(as.formula(paste0("~", v)), ~adv, des)
  est <- 100 * as.numeric(coef(r)); se <- 100 * as.numeric(SE(r)); h <- qt(0.975, df) * se
  data.frame(quantity = v, estimate = est, se = se, lo = est - h, hi = est + h)
}
vars <- c("rb_k10", "dt_all_loss", "d_dt", "t1_k10", "d_t1", "obs", "t2", "d_t2", "d_21", "d_k1", "d_k3", "d_k5", "d_k20", "d_k50", "d_r01", "d_nocopi")
out <- do.call(rbind, lapply(vars, one))
out$clusters <- length(unique(d$cluster)); out$df <- df; out$applications <- nrow(d)
write.csv(out, args[2], row.names = FALSE)
print(out, digits = 5)
