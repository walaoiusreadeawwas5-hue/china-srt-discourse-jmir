# R >= 4.4 environment for Figures 2-4 (`post_g4_manuscript_pipeline/step5_generate_r_figures.R`)
required_pkgs <- c(
  "ggplot2",
  "patchwork",
  "svglite",
  "scales",
  "dplyr",
  "tidyr",
  "readr",
  "forcats"
)
missing_pkgs <- required_pkgs[!vapply(required_pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing_pkgs) > 0) {
  install.packages(missing_pkgs, repos = "https://cloud.r-project.org")
}
cat("All required R packages verified.\n")
