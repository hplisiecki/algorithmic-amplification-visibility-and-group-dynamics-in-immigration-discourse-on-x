args <- commandArgs(trailingOnly=FALSE)
script <- sub("^--file=", "", args[grepl("^--file=", args)][1])
root <- normalizePath(dirname(script), winslash="/")
setwd(root)
dir.create(".r-library", showWarnings=FALSE)
.libPaths(c(file.path(root, ".r-library"), .libPaths()))
if (!requireNamespace("renv", quietly=TRUE)) {
  install.packages("renv", lib=".r-library", repos="https://cloud.r-project.org")
}
renv::restore(project=root, lockfile="renv.lock", library=file.path(root, ".r-library"), prompt=FALSE)
