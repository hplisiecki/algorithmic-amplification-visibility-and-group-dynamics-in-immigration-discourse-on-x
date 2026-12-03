args <- commandArgs(trailingOnly=FALSE)
script <- sub("^--file=", "", args[grepl("^--file=", args)][1])
ROOT <- normalizePath(file.path(dirname(script), ".."), winslash="/")
setwd(ROOT)
.libPaths(c(file.path(ROOT, ".r-library"), .libPaths()))

suppressPackageStartupMessages({
  library(lme4)
  library(readr)
  library(jsonlite)
  library(clubSandwich)
  library(performance)
  library(DHARMa)
})
source("analysis/inference.R")

config <- fromJSON("config.json")
set.seed(config$seed)
for (p in c("data", "results", "cache", "results/diagnostics")) dir.create(p, recursive=TRUE, showWarnings=FALSE)

data <- read_csv("data/analysis.csv", col_types=cols(id=col_character(), author_id=col_character()),
                 show_col_types=FALSE)
data$author_id <- factor(data$author_id)

# Average ranks handle tied reaction counts consistently. Convert ranks to normal quantiles.
inrt <- function(x) {
  if (any(!is.finite(x))) stop("Nonfinite engagement input")
  qnorm((rank(x, ties.method="average")-.5)/length(x))
}

data$engagement <- inrt(data$PCA1)

logs <- log1p(data$impression_count)
mean_log <- mean(logs)
sd_log <- sd(logs)
stopifnot(is.finite(sd_log), sd_log > 0)
data$exposure <- (logs-mean_log)/sd_log

controls <- "Fear + Anger + has_link + tweet_length_n + hashtag_count_n + mention_count_n + followers_count_n"
frames <- paste(config$frames, collapse=" + ")
interactions <- paste(paste0(config$frames, "*exposure"), collapse=" + ")
primary_rhs <- paste(interactions, controls, "I(exposure^2)", sep=" + ")

models <- list()
fit <- function(name, rhs, response="engagement", dataset=data) {
  model <- lmer(
    as.formula(paste(response, "~", rhs, "+ (1|author_id)")),
    data=dataset, REML=FALSE,
    control=lmerControl(optimizer="bobyqa", optCtrl=list(maxfun=200000))
  )
  models[[name]] <<- model
  cat("Fitted", name, "\n")
  flush.console()
  invisible(model)
}

fit("null", "1")
fit("framing", frames)
fit("structural", paste(frames, "has_link + tweet_length_n + hashtag_count_n + mention_count_n + followers_count_n", sep=" + "))
fit("baseline", paste(frames, controls, sep=" + "))
fit("exposure", paste(frames, controls, "exposure", sep=" + "))

# The primary model adds exposure curvature while its framing interactions stay linear.
fit("moderation", paste(interactions, controls, sep=" + "))
fit("primary", primary_rhs)

# Decompose every primary-model design column, including controls and interactions.
# This separates author means from deviations around those means.
design <- model.matrix(models$primary)[, -1, drop=FALSE]
within_data <- data
terms <- character()
mapping <- list()
for (j in seq_len(ncol(design))) {
  between <- ave(design[,j], data$author_id, FUN=mean)
  values <- list(within=design[,j]-between, between=between)
  # Constant components cannot explain variation, so omit them from the formula.
  for (component in names(values)) {
    if (sd(values[[component]]) <= 1e-12) next
    name <- paste0(make.names(colnames(design)[j]), "_", component)
    within_data[[name]] <- values[[component]]
    terms <- c(terms, name)
    mapping[[length(mapping) + 1]] <- data.frame(
      term=name, original=colnames(design)[j], component=component
    )
  }
}

fit("within_between", paste(terms, collapse=" + "), dataset=within_data)
write_csv(do.call(rbind, mapping), "results/within_between_terms.csv")

components <- c(likes="like_count", retweets="retweet_count", replies="reply_count", quotes="quote_count")
for (name in names(components)) {
  component_data <- data
  # Recompute ranks for this outcome rather than reusing composite-engagement ranks.
  component_data$component <- inrt(data[[components[[name]]]])
  fit(paste0("component_", name), primary_rhs, response="component", dataset=component_data)
}

saveRDS(models, "cache/models.rds")
coefficients <- list()
primary_inference <- NULL
component_curves <- list()
component_grid <- exp(seq(0, log1p(max(data$impression_count)), length.out=100))-1
for (name in names(models)) {
  cat("Inference", name, "\n")
  flush.console()
  inference <- cluster_inference(models[[name]], name, config$inference$confidence_level)
  coefficients[[name]] <- inference$table
  if (name == "primary") primary_inference <- inference
  if (startsWith(name, "component_")) {
    component_curves[[name]] <- cbind(outcome=sub("component_", "", name),
      frame_slopes(models[[name]], inference, component_grid, mean_log, sd_log,
                   config$frames, config$inference$confidence_level))
  }
}
write_csv(do.call(rbind, coefficients), "results/coefficients.csv")
write_csv(do.call(rbind, component_curves), "results/component_marginal_curves.csv")

summary_model <- function(model, name) {
  r2 <- suppressWarnings(r2_nakagawa(model))
  list(n=nobs(model), authors=nlevels(model.frame(model)$author_id), AIC=AIC(model),
       marginal_R2=if(is.list(r2)) unname(r2$R2_marginal) else NA_real_,
       conditional_R2=if(is.list(r2)) unname(r2$R2_conditional) else NA_real_,
       singular=isSingular(model), optimizer_code=model@optinfo$conv$opt,
       convergence_messages=model@optinfo$conv$lme4$messages)
}
fit_summary <- list()
for (name in names(models)) {
  fit_summary[[name]] <- summary_model(models[[name]], name)
}

# Compare adjacent models under their maximum-likelihood fits.
# These likelihood-ratio tests are not cluster-robust coefficient tests.
pairs <- list(c("null","framing"), c("framing","structural"), c("structural","baseline"),
              c("baseline","exposure"), c("exposure","moderation"), c("moderation","primary"))
comparisons <- list()
for (pair in pairs) {
  smaller <- models[[pair[1]]]
  larger <- models[[pair[2]]]
  comparison <- anova(smaller, larger)
  comparisons[[length(comparisons) + 1]] <- list(
    from=pair[1], to=pair[2], chisq=comparison$Chisq[2], df=comparison$Df[2],
    p=comparison[["Pr(>Chisq)"]][2], delta_AIC=AIC(larger) - AIC(smaller)
  )
}

grid <- exp(seq(0, log1p(max(data$impression_count)), length.out=100))-1
write_csv(frame_slopes(models$primary, primary_inference, grid, mean_log, sd_log, config$frames, config$inference$confidence_level),
          "results/marginal_curves.csv")
write_csv(frame_slopes(models$primary, primary_inference, c(0,1000),
                       mean_log, sd_log, config$frames, config$inference$confidence_level), "results/marginal_effects.csv")

diagnostics <- list()
for (name in c("baseline", "moderation", "primary")) {
  sim <- simulateResiduals(models[[name]], n=config$diagnostics$simulations,
                           refit=FALSE, seed=config$diagnostics$seed)
  png(paste0("results/diagnostics/", name, ".png"), width=1600, height=800, res=150)
  plot(sim)
  dev.off()
  diagnostics[[name]] <- list(uniformity_p=testUniformity(sim, plot=FALSE)$p.value,
     dispersion_p=testDispersion(sim, plot=FALSE)$p.value,
     outlier_p=testOutliers(sim, plot=FALSE, type="bootstrap")$p.value)
}

# Inspect collinearity in the baseline and linear-exposure moderation models.
vif <- lapply(models[c("baseline","moderation")], function(model) as.data.frame(check_collinearity(model)))

null_author_variance <- as.numeric(VarCorr(models$null)$author_id[1,1])
null_icc <- null_author_variance / (null_author_variance + sigma(models$null)^2)
report <- list(sample=list(n=nrow(data), authors=nlevels(data$author_id), mean_log_impressions=mean_log,
               sd_log_impressions=sd_log, zero_impressions=sum(data$impression_count == 0)),
               null_ICC=null_icc, models=fit_summary, comparisons=comparisons,
               diagnostics=diagnostics, VIF=vif,
               inference=list(covariance="CR2", degrees_of_freedom="Satterthwaite", p_values="unadjusted",
                              confidence_level=config$inference$confidence_level),
               versions=setNames(lapply(c("lme4","clubSandwich","performance","DHARMa"),
                 function(p) as.character(packageVersion(p))), c("lme4","clubSandwich","performance","DHARMa")))
write_json(report, "results/models.json", pretty=TRUE, auto_unbox=TRUE, digits=NA, na="null")

capture.output(sessionInfo(), file="results/R_session.txt")
cat("Model analysis complete.\n")
