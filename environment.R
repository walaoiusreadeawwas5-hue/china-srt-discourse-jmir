# Install and check R dependencies for the figure export script (R >= 4.4).
required_pkgs <- c(
  "ggplot2",
  "patchwork",
  "svglite",
  "scales",
  "dplyr",
  "tidyr",
  "readr",
  "jsonlite",
  "ggrepel",
  "forcats"
)
missing_pkgs <- required_pkgs[!vapply(required_pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing_pkgs) > 0) {
  install.packages(missing_pkgs, repos = "https://cloud.r-project.org")
}
missing_pkgs <- required_pkgs[!vapply(required_pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing_pkgs) > 0) {
  stop("R packages still unavailable: ", paste(missing_pkgs, collapse = ", "))
}
cat("All required R packages verified.\n")
