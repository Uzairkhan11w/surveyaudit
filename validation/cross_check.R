# Recompute surveyaudit's statistics in base R, from the published formulas.
# Called by cross_check.py; reads survey.csv, writes r.csv (name,value).
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1], stringsAsFactors = FALSE)
out <- list()

# Whipple, ages 23-62
band <- d$age >= 23 & d$age <= 62
out$whipple <- 500 * sum(band & d$age %% 5 == 0) / sum(band)

# Myers' blended index, ages 10-89. Same steps as check_heaping_myers(method = "orig")
# in the DemoTools package: digits x decades, drop the oldest decade, then the youngest.
VA <- matrix(tabulate(factor(d$age, levels = 10:89), 80), nrow = 10)
TAB <- rowSums(VA[, -ncol(VA)]) * 1:10 + rowSums(VA[, -1]) * 9:0
out$myers <- sum(abs(TAB / sum(TAB) - 0.1)) * 50

# Whipple standard error: delete-one-village jackknife (a different route to the same quantity)
share <- function(x) { b <- x$age >= 23 & x$age <= 62; sum(b & x$age %% 5 == 0) / sum(b) }
v <- unique(d$psu); m <- length(v)
jk <- sapply(v, function(k) share(d[d$psu != k, ]))
out$whipple_se_clustered <- 500 * sqrt((m - 1) / m * sum((jk - mean(jk))^2))

# Kish design effect
w <- d$weight
out$kish_deff <- 1 + mean((w - mean(w))^2) / mean(w)^2

# ICC from R's own ANOVA table
a <- anova(lm(spend ~ factor(psu), data = d))
nj <- table(d$psu); N <- sum(nj); k <- length(nj)
m0 <- (N - sum(nj^2) / N) / (k - 1)
out$icc <- (a[1, 3] - a[2, 3]) / (a[1, 3] + (m0 - 1) * a[2, 3])

# Benford chi-square
lead <- as.integer(substr(gsub("^[0.]+", "", format(d$asset, scientific = FALSE, trim = TRUE)), 1, 1))
out$benford_chi2 <- unname(chisq.test(tabulate(lead, 9), p = log10(1 + 1 / 1:9))$statistic)

# Interviewer tests
g <- d$enum == "ENUM_03"
out$rate_chisq_p <- chisq.test(table(g, d$employed), correct = FALSE)$p.value
out$rate_fisher_p <- fisher.test(table(g, d$rare))$p.value
out$rate_cmh_p <- mantelhaen.test(table(g, d$employed, d$district), correct = TRUE)$p.value
out$wilcoxon_p <- wilcox.test(d$minutes[g], d$minutes[!g], exact = FALSE, correct = FALSE)$p.value

# van Elteren: stratum rank sums weighted by 1 / (N_h + 1)
num <- 0; den <- 0
for (h in unique(d$district)) {
  i <- d$district == h; r <- rank(d$minutes[i]); n1 <- sum(g[i]); n <- sum(i); n2 <- n - n1
  tie <- table(d$minutes[i])
  num <- num + (sum(r[g[i]]) - n1 * (n + 1) / 2) / (n + 1)
  den <- den + n1 * n2 / 12 * ((n + 1) - sum(tie^3 - tie) / (n * (n - 1))) / (n + 1)^2
}
out$van_elteren_p <- 2 * pnorm(-abs(num) / sqrt(den))
q <- p.adjust(c(0.001, 0.012, 0.03, 0.04, 0.2, 0.7), "BH")
for (i in seq_along(q)) out[[paste0("bh_q", i)]] <- q[i]
write.csv(data.frame(name = names(out), value = sprintf("%.12g", unlist(out))), args[2], row.names = FALSE)
