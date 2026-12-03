
satterthwaite_df <- function(working, contrast) {
  # clubSandwich supplies the working-model matrices for the chosen coefficient
  # or linear contrast. Their traces determine its effective degrees of freedom.
  dimensions <- dim(working$H)
  stopifnot(length(dimensions) == 3)
  # Work with small matrices instead of allocating an author-by-author matrix.
  # This is algebraically the same trace calculation used by clubSandwich.
  H <- matrix(working$H, nrow=dimensions[1])
  projected_H <- matrix(as.numeric(contrast %*% H), nrow=dimensions[2])
  diagonal <- vapply(working$G, function(G) {
    sum(as.numeric(contrast %*% G)^2)
  }, numeric(1))
  # The relevant matrix is diag(diagonal) - t(projected_H) %*% projected_H.
  # Compute its trace and squared norm without constructing that large matrix.
  matrix_trace <- sum(diagonal) - sum(projected_H^2)
  squared_norm <- sum(diagonal^2) -
    2 * sum(diagonal * colSums(projected_H^2)) +
    sum(tcrossprod(projected_H)^2)
  if (!is.finite(squared_norm) || squared_norm <= 0) {
    stop("Invalid CR2 contrast information")
  }
  matrix_trace^2 / squared_norm
}


cluster_inference <- function(model, name, level=.95) {
  authors <- lme4::getME(model, "flist")[[1]]
  covariance <- clubSandwich::vcovCR(model, cluster=authors, type="CR2")
  # These package matrices are also used to compute contrast-specific degrees
  # of freedom. The package version is fixed by the R dependency lock.
  get_working_matrices <- getFromNamespace("get_GH", "clubSandwich")
  working <- get_working_matrices(model, covariance)
  estimates <- lme4::fixef(model)
  standard_errors <- sqrt(diag(covariance))
  degrees_of_freedom <- vapply(seq_along(estimates), function(column) {
    contrast <- rep(0, length(estimates))
    contrast[column] <- 1
    satterthwaite_df(working, contrast)
  }, numeric(1))
  critical <- qt((1 + level) / 2, degrees_of_freedom)
  statistic <- estimates / standard_errors
  table <- data.frame(
    model=name, term=names(estimates),
    B=unname(estimates), SE=unname(standard_errors), df=degrees_of_freedom,
    statistic=unname(statistic),
    p=unname(2 * pt(-abs(statistic), degrees_of_freedom)),
    CI_low=unname(estimates - critical * standard_errors),
    CI_high=unname(estimates + critical * standard_errors),
    row.names=NULL
  )
  list(table=table, covariance=covariance, working=working)
}


frame_slopes <- function(model, inference, impressions, mean_log, sd_log, frames, level=.95) {
  # A framing slope is its main coefficient plus its interaction coefficient
  # multiplied by the standardized log-impression value.
  estimates <- lme4::fixef(model)
  rows <- list()
  for (frame in frames) {
    for (count in impressions) {
      contrast <- setNames(rep(0, length(estimates)), names(estimates))
      contrast[frame] <- 1
      interaction <- intersect(
        c(paste0(frame, ":exposure"), paste0("exposure:", frame)),
        names(estimates)
      )
      stopifnot(length(interaction) == 1)
      contrast[interaction] <- (log1p(count) - mean_log) / sd_log
      # Include covariance between the main effect and interaction in the SE.
      estimate <- sum(contrast * estimates)
      standard_error <- sqrt(drop(contrast %*% inference$covariance %*% contrast))
      df <- satterthwaite_df(inference$working, contrast)
      critical <- qt((1 + level) / 2, df)
      rows[[length(rows) + 1]] <- data.frame(
        frame=frame, impressions=count, B=estimate, SE=standard_error, df=df,
        CI_low=estimate - critical * standard_error,
        CI_high=estimate + critical * standard_error,
        p=2 * pt(-abs(estimate / standard_error), df)
      )
    }
  }
  do.call(rbind, rows)
}
