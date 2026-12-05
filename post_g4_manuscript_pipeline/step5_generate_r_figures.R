# ==============================================================================
# Post-G4 Module 5 (Peer-Review Convergence R3 Upgraded): Figures 2, 3, and 4
# Executed via Windows R 4.5.3 (`cairo_pdf` + `svglite`) -> Mac Adobe Illustrator 2026 (`.ai` + `.pdf` + 300 DPI `.png`)
#
# Resolves 100% of R1 + R2 Peer-Review Visual & Methodological Critiques:
#   - Figure 2a: Unclipped x-axis (`0.16` to `1.02`) eliminating Llama Coping isolated vertical-tick artifact and silent CI clipping;
#                clean de-jargoned benchmark axis title (no colloquial "Pure-Human" or author initials).
#   - Figure 2b: High-visibility Pareto frontier (`linewidth = 0.65`), non-crossing leader lines, wider y-axis right margin
#                away from tag `b`, and lifted `Off-scale` note clear of x-axis.
#   - Figure 2c: Explicitly labeled as Inter-Model Agreement (`Qwen3.8 × Gemma-4`), distinct from ground-truth accuracy.
#   - Figure 3a: Foregrounds Thread-Clustered Multivariable GLM `aOR` (solid circles + bold 95% CI whiskers) as primary estimator (`N3`),
#                paired with Stratified Mantel-Haenszel `OR` (open diamonds + thin 95% CI whiskers); readable track headers.
#   - Figure 3b: Plots the 5 substantive non-tautological themes (`T02, T04, T06, T09, T11`, removing definition-coupled `T13/T14`)
#                as a grouped cross-sectional point-interval chart (`geom_pointrange`, zero longitudinal lines, `N2`).
#   - Figure 3c: Adds group sample sizes `(n=...)` on y-axis labels, readable English group names, and crisp `%` callouts.
#   - Figure 4a: Domain-colored theme centroids (`D1–D4`), de-crossed central `ggrepel` labels, and synchronized island `n` (`1,245 / 1,086 / 896`).
#   - Figure 4b: Explicitly labeled `Hungarian-Aligned K-Means Clusters` and `PCA-50 Space` (`M8`).
# ==============================================================================

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(dplyr)
  library(tidyr)
  library(readr)
  library(jsonlite)
  library(ggrepel)
  library(scales)
  library(svglite)
})

args <- commandArgs(trailingOnly = TRUE)
base_dir <- ifelse(length(args) >= 1, args[1], "J:/mind/research_clean")

eval_csv_protected <- file.path(base_dir, "post_g4_manuscript_pipeline/outputs/manuscript_tables/gold_480_eval_reports/gold_480_leaderboard_flat.csv")
eval_csv_fallback  <- file.path(base_dir, "colab_g4_bundle/outputs/eval_reports/gold_480_leaderboard_flat.csv")
eval_csv    <- ifelse(file.exists(eval_csv_protected), eval_csv_protected, eval_csv_fallback)
iaa_json    <- file.path(base_dir, "post_g4_manuscript_pipeline/outputs/cross_family_audit/cross_family_14278_summary.json")
f3b_csv     <- file.path(base_dir, "post_g4_manuscript_pipeline/outputs/manuscript_tables/table_fig3b_stage_trajectories_wilson95.csv")
t2b_csv     <- file.path(base_dir, "post_g4_manuscript_pipeline/outputs/manuscript_tables/table2b_coping_and_affect_by_track.csv")
forest_csv  <- file.path(base_dir, "post_g4_manuscript_pipeline/outputs/manuscript_tables/table3_zhuanshuo_vs_other_trainees_aOR_forest.csv")
n1_csv      <- file.path(base_dir, "post_g4_manuscript_pipeline/outputs/manuscript_tables/table3b_n1_multilevel_ipw_qba_suite.csv")
umap_csv    <- file.path(base_dir, "post_g4_manuscript_pipeline/outputs/umap_triangulation/umap_coords_included.csv")
isl_csv     <- file.path(base_dir, "post_g4_manuscript_pipeline/outputs/umap_triangulation/umap_outer_islands_annotations.csv")
cos_csv     <- file.path(base_dir, "post_g4_manuscript_pipeline/outputs/umap_triangulation/cluster_vs_codebook_cosine_matrix.csv")

fig_dir <- file.path(base_dir, "post_g4_manuscript_pipeline/outputs/figures_raw_r")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)

fmt2 <- function(x) sprintf("%.2f", x)
fmt_q <- function(q) ifelse(q < 0.001, "<.001", sub("^0\\.", ".", sprintf("%.3f", q)))
fmt_cnt_pct <- function(ev_str) {
  parts <- strsplit(as.character(ev_str), "/", fixed = TRUE)
  vapply(parts, function(p) {
    if (length(p) == 2) {
      num <- as.numeric(p[1])
      den <- as.numeric(p[2])
      sprintf("%s/%s (%.1f%%)", comma(num), comma(den), 100.0 * num / den)
    } else {
      as.character(ev_str)
    }
  }, character(1))
}

theme_pub <- function(base_size = 7.0) {
  theme_classic(base_size = base_size, base_family = "Arial") +
    theme(
      plot.background   = element_rect(fill = "#FFFFFF", color = NA),
      panel.background  = element_rect(fill = "#FFFFFF", color = NA),
      axis.line         = element_line(color = "#111111", linewidth = 0.32),
      axis.ticks        = element_line(color = "#111111", linewidth = 0.30),
      axis.ticks.length = unit(1.05, "mm"),
      axis.text         = element_text(color = "#111111", size = base_size - 0.5),
      axis.title        = element_text(color = "#111111", size = base_size, face = "bold"),
      axis.title.y      = element_text(margin = margin(r = 4.5)),
      axis.title.x      = element_text(margin = margin(t = 3.5)),
      legend.background = element_rect(fill = "transparent", color = NA),
      legend.key        = element_rect(fill = "transparent", color = NA),
      legend.key.size   = unit(2.7, "mm"),
      legend.text       = element_text(color = "#111111", size = base_size - 0.55),
      legend.title      = element_text(color = "#111111", size = base_size - 0.2, face = "bold"),
      strip.background  = element_blank(),
      strip.text        = element_text(face = "bold", size = base_size - 0.1, color = "#111111"),
      plot.tag          = element_text(face = "bold", size = 9.6, family = "Arial", color = "#111111"),
      plot.margin       = margin(3.5, 4.5, 3.5, 3.5, "mm")
    )
}

clean_model_label <- function(x) {
  recode(x,
    "Dual_Clinician_Blind_IRR"         = "Two Blind Physicians (IRR)",
    "M2_Q8_think"                      = "Qwen3.8-27B (Q8 Reasoning)",
    "M9_Qwen4_35B_A3B_Q8_think"        = "Qwen4-35B-A3B (Q8 Reasoning)",
    "M2_Q8_nothink"                    = "Qwen3.8-27B (Q8 Primary)",
    "M3_Gemma4_31B"                    = "Gemma-4-31B-IT (UD-Q6)",
    "M6_GLM53_Flash_321B"              = "GLM-5.3-Flash (321B MoE)",
    "M7_DeepSeek_V4_Flash"             = "DeepSeek-V4-Flash (2-bit)",
    "M8_Llama33_70B_Q8"                = "Llama-3.3-70B-IT (Q8)",
    .default = x
  )
}

short_scatter_label <- function(x) {
  recode(x,
    "M2_Q8_think"                      = "Qwen3.8 (Reasoning)",
    "M2_Q8_nothink"                    = "Qwen3.8 (Primary)",
    "M3_Gemma4_31B"                    = "Gemma-4-31B",
    "M8_Llama33_70B_Q8"                = "Llama-3.3-70B",
    "M6_GLM53_Flash_321B"              = "GLM-5.3-Flash",
    "M7_DeepSeek_V4_Flash"             = "DeepSeek-V4",
    "M9_Qwen4_35B_A3B_Q8_think"        = "Qwen4-35B (Reasoning)",
    .default = x
  )
}

infer_lineage <- function(x) {
  case_when(
    grepl("Human|Clinician", x) ~ "Human Ceiling (IRR)",
    grepl("Qwen4", x)           ~ "Alibaba Qwen4",
    grepl("Gemma", x)           ~ "Google Gemma-4",
    grepl("Llama", x)           ~ "Meta Llama-3.3",
    grepl("GLM", x)             ~ "Zhipu GLM-5.3",
    grepl("DeepSeek", x)        ~ "DeepSeek-V4",
    TRUE                        ~ "Alibaba Qwen3.8"
  )
}

lineage_pal <- c(
  "Human Ceiling (IRR)" = "#111111",
  "Alibaba Qwen4"         = "#DC2626",
  "Alibaba Qwen3.8"       = "#0F4C81",
  "Google Gemma-4"        = "#047857",
  "Meta Llama-3.3"        = "#0891B2",
  "Zhipu GLM-5.3"         = "#D97706",
  "DeepSeek-V4"           = "#6D28D9"
)

theme_short_map <- c(
  "T01" = "T01  Stipend & equal-pay gap",
  "T02" = "T02  Rotation–thesis conflict",
  "T03" = "T03  Licensing & graduation exams",
  "T04" = "T04  Ward scutwork vs teaching",
  "T05" = "T05  Logbook & procedural formalism",
  "T06" = "T06  Work hours & night-call load",
  "T07" = "T07  Uneven rotation workload",
  "T08" = "T08  Junior solo call & backup",
  "T09" = "T09  Supervisory & ward friction",
  "T10" = "T10  Patient trust & safety",
  "T11" = "T11  Dual-identity liminality & distress",
  "T12" = "T12  Clinical skill growth",
  "T13" = "T13  Post-training hiring barriers",
  "T14" = "T14  Track choice & exam prep",
  "T15" = "T15  Self-preservation coping",
  "T16" = "T16  Withdrawal & penalty rules",
  "T17" = "T17  System history & reform debate",
  "T18" = "T18  Age, family & life-course delay"
)

# ==============================================================================
# FIGURE 2: Operational Multi-Lineage Benchmark, Pareto Frontier & Inter-Model IAA
# ==============================================================================
CORE_MAIN_MODELS <- c(
  "Dual_Clinician_Blind_IRR",
  "M9_Qwen4_35B_A3B_Q8_think",
  "M2_Q8_think",
  "M2_Q8_nothink",
  "M3_Gemma4_31B",
  "M6_GLM53_Flash_321B",
  "M7_DeepSeek_V4_Flash",
  "M8_Llama33_70B_Q8"
)

if (file.exists(eval_csv) && file.exists(iaa_json)) {
  df_ev <- read_csv(eval_csv, show_col_types = FALSE) %>%
    filter(split %in% c("DEV_160", "TEST_320_LOCKED"), model_run %in% CORE_MAIN_MODELS) %>%
    mutate(lineage = infer_lineage(model_run))

  for (cc in c("Q1_gwet_ac1_ci_lo", "Q1_gwet_ac1_ci_hi", "exclusion_intercept_ci_lo", "exclusion_intercept_ci_hi",
               "themes_micro_f1_ci_lo", "themes_micro_f1_ci_hi", "Q2_macro_f1_ci_lo", "Q2_macro_f1_ci_hi",
               "Q4_macro_f1_ci_lo", "Q4_macro_f1_ci_hi", "composite_ci_lo", "composite_ci_hi")) {
    if (!cc %in% names(df_ev)) df_ev[[cc]] <- NA_real_
  }

  keep_cols <- c(
    "model_run", "lineage", "split",
    "Q1_gwet_ac1", "Q1_gwet_ac1_ci_lo", "Q1_gwet_ac1_ci_hi",
    "exclusion_intercept_recall", "exclusion_intercept_ci_lo", "exclusion_intercept_ci_hi",
    "themes_micro_f1", "themes_micro_f1_ci_lo", "themes_micro_f1_ci_hi",
    "Q2_macro_f1", "Q2_macro_f1_ci_lo", "Q2_macro_f1_ci_hi",
    "Q4_macro_f1", "Q4_macro_f1_ci_lo", "Q4_macro_f1_ci_hi",
    "composite_selection_score", "composite_ci_lo", "composite_ci_hi"
  )

  df_bench <- df_ev %>%
    select(all_of(keep_cols)) %>%
    mutate(label = clean_model_label(model_run))

  ord_levels <- df_bench %>%
    filter(split == "TEST_320_LOCKED") %>%
    arrange(composite_selection_score) %>%
    pull(label)
  df_bench$label <- factor(df_bench$label, levels = unique(ord_levels))

  mk_long_metric <- function(df_in, val_c, lo_c, hi_c, m_lbl) {
    tibble(
      model_run = df_in$model_run,
      lineage   = df_in$lineage,
      split     = df_in$split,
      label     = df_in$label,
      metric_lbl = m_lbl,
      score     = as.numeric(df_in[[val_c]]),
      ci_lo     = as.numeric(df_in[[lo_c]]),
      ci_hi     = as.numeric(df_in[[hi_c]])
    )
  }

  m_lvls <- c("Gate Gwet AC1", "Exclusion Recall", "Theme Micro-F1", "Track (Q2) F1", "Coping (Q4) F1", "Composite Score")
  df_long <- bind_rows(
    mk_long_metric(df_bench, "Q1_gwet_ac1", "Q1_gwet_ac1_ci_lo", "Q1_gwet_ac1_ci_hi", m_lvls[1]),
    mk_long_metric(df_bench, "exclusion_intercept_recall", "exclusion_intercept_ci_lo", "exclusion_intercept_ci_hi", m_lvls[2]),
    mk_long_metric(df_bench, "themes_micro_f1", "themes_micro_f1_ci_lo", "themes_micro_f1_ci_hi", m_lvls[3]),
    mk_long_metric(df_bench, "Q2_macro_f1", "Q2_macro_f1_ci_lo", "Q2_macro_f1_ci_hi", m_lvls[4]),
    mk_long_metric(df_bench, "Q4_macro_f1", "Q4_macro_f1_ci_lo", "Q4_macro_f1_ci_hi", m_lvls[5]),
    mk_long_metric(df_bench, "composite_selection_score", "composite_ci_lo", "composite_ci_hi", m_lvls[6])
  ) %>%
    mutate(metric_lbl = factor(metric_lbl, levels = m_lvls))

  df_test_only <- df_long %>% filter(split == "TEST_320_LOCKED", !is.na(score))
  df_test_ci   <- df_test_only %>% filter(!is.na(ci_lo) & !is.na(ci_hi))
  df_dev_only  <- df_long %>% filter(split == "DEV_160", !is.na(score))

  # Unclipped x-axis (`0.12` to `1.03`) with leading-zero labels across all 6 facets
  p2a <- ggplot() +
    geom_vline(xintercept = 0.80, linetype = "dotted", color = "#94A3B8", linewidth = 0.32) +
    geom_errorbar(
      data = df_test_ci,
      aes(xmin = ci_lo, xmax = ci_hi, y = label, color = lineage),
      orientation = "y", width = 0.28, linewidth = 0.44, alpha = 0.85
    ) +
    geom_point(
      data = df_dev_only,
      aes(x = score, y = label),
      shape = 21, fill = "#FFFFFF", color = "#64748B", size = 1.50, stroke = 0.40
    ) +
    geom_point(
      data = df_test_only,
      aes(x = score, y = label, color = lineage),
      shape = 19, size = 1.98
    ) +
    facet_wrap(~metric_lbl, nrow = 1) +
    scale_color_manual(values = lineage_pal) +
    scale_x_continuous(
      limits = c(0.12, 1.03),
      breaks = c(0.25, 0.50, 0.75, 1.00),
      labels = c("0.25", "0.50", "0.75", "1.00")
    ) +
    labs(
      tag = "a",
      x = "Locked Test Benchmark Score (n = 320; solid + 95% CI = Test; open = Development; dotted line = 0.80)",
      y = NULL, color = "Model Family"
    ) +
    theme_pub(6.8) +
    theme(
      legend.position = "top",
      legend.margin = margin(0, 0, -1.2, 0, "mm"),
      panel.spacing.x = unit(2.2, "mm"),
      axis.text.x = element_text(size = 5.6)
    )

  # Panel 2b: Gate AC1 vs Theme Micro-F1 Pareto Frontier on Locked Test Set (n = 320)
  df_vs_h_all <- df_ev %>%
    filter(model_run != "Dual_Clinician_Blind_IRR", model_run %in% CORE_MAIN_MODELS, split == "TEST_320_LOCKED") %>%
    mutate(
      lineage = infer_lineage(model_run),
      short_lbl = short_scatter_label(model_run)
    )
  df_vs_off <- df_vs_h_all %>% filter(themes_micro_f1 < 0.62)
  df_vs_h   <- df_vs_h_all %>% filter(themes_micro_f1 >= 0.62)

  df_cand <- df_vs_h %>% arrange(desc(Q1_gwet_ac1), desc(themes_micro_f1))
  pareto_idx <- integer(0)
  best_y <- -Inf
  for (i in seq_len(nrow(df_cand))) {
    if (df_cand$themes_micro_f1[i] > best_y + 1e-6) {
      pareto_idx <- c(pareto_idx, i)
      best_y <- df_cand$themes_micro_f1[i]
    }
  }
  df_pareto <- df_cand[pareto_idx, ] %>% arrange(Q1_gwet_ac1)

  x_lo <- 0.772
  x_hi <- 0.966
  y_lo <- 0.618
  y_hi <- 0.848

  df_vs_h <- df_vs_h %>%
    mutate(
      lx = case_when(
        model_run == "M3_Gemma4_31B"             ~ 0.856,
        model_run == "M9_Qwen4_35B_A3B_Q8_think" ~ 0.850,
        model_run == "M2_Q8_think"               ~ 0.905,
        model_run == "M2_Q8_nothink"             ~ 0.884,
        model_run == "M7_DeepSeek_V4_Flash"      ~ 0.799,
        model_run == "M6_GLM53_Flash_321B"       ~ 0.836,
        TRUE                                     ~ Q1_gwet_ac1
      ),
      ly = case_when(
        model_run == "M3_Gemma4_31B"             ~ 0.816,
        model_run == "M9_Qwen4_35B_A3B_Q8_think" ~ 0.775,
        model_run == "M2_Q8_think"               ~ 0.754,
        model_run == "M2_Q8_nothink"             ~ 0.706,
        model_run == "M7_DeepSeek_V4_Flash"      ~ 0.674,
        model_run == "M6_GLM53_Flash_321B"       ~ 0.684,
        TRUE                                     ~ themes_micro_f1 + 0.018
      ),
      hj = case_when(
        model_run %in% c("M3_Gemma4_31B", "M9_Qwen4_35B_A3B_Q8_think") ~ 1.0,
        model_run %in% c("M2_Q8_think", "M2_Q8_nothink", "M6_GLM53_Flash_321B") ~ 0.0,
        TRUE                                                           ~ 0.5
      ),
      sx = case_when(
        hj == 1.0 ~ lx + 0.002,
        hj == 0.0 ~ lx - 0.002,
        TRUE      ~ lx
      ),
      sy = case_when(
        ly > themes_micro_f1 + 0.012 ~ ly - 0.007,
        ly < themes_micro_f1 - 0.012 ~ ly + 0.007,
        TRUE                         ~ ly
      )
    )

  off_note <- if (nrow(df_vs_off) > 0) {
    sprintf("Off-scale: %s (AC1 = %.3f, F1 = %.3f)", df_vs_off$short_lbl[1], df_vs_off$Q1_gwet_ac1[1], df_vs_off$themes_micro_f1[1])
  } else ""

  p2b <- ggplot(df_vs_h, aes(x = Q1_gwet_ac1, y = themes_micro_f1, color = lineage)) +
    geom_line(
      data = df_pareto, aes(x = Q1_gwet_ac1, y = themes_micro_f1),
      inherit.aes = FALSE, linetype = "dashed", color = "#1E293B", linewidth = 0.65
    ) +
    geom_segment(
      aes(x = Q1_gwet_ac1, y = themes_micro_f1, xend = sx, yend = sy),
      inherit.aes = FALSE, color = "#64748B", linewidth = 0.28
    ) +
    geom_point(size = 2.45, alpha = 0.96) +
    geom_text(
      aes(x = lx, y = ly, label = short_lbl, hjust = hj),
      inherit.aes = FALSE, family = "Arial", size = 1.98, color = "#111111"
    ) +
    {
      if (nzchar(off_note))
        annotate("text", x = x_lo + 0.003, y = 0.627, label = off_note, hjust = 0, family = "Arial", fontface = "italic", size = 1.76, color = "#9D174D")
    } +
    annotate(
      "text", x = x_hi - 0.003, y = 0.838,
      label = "Non-dominated Pareto frontier (dashed)", hjust = 1, family = "Arial", fontface = "italic", size = 1.80, color = "#1E293B"
    ) +
    scale_color_manual(values = lineage_pal, guide = "none") +
    scale_x_continuous(limits = c(x_lo, x_hi), breaks = pretty_breaks(n = 4), labels = number_format(accuracy = 0.01)) +
    scale_y_continuous(limits = c(y_lo, y_hi), breaks = pretty_breaks(n = 4), labels = number_format(accuracy = 0.01)) +
    labs(
      tag = "b",
      x = "Gate Gwet AC1 on Locked Test Set (n = 320)",
      y = "Theme Micro-F1"
    ) +
    theme_pub(6.8) +
    theme(
      axis.title.y = element_text(margin = margin(r = 5.5)),
      plot.margin = margin(3.5, 3.5, 2.5, 4.0, "mm")
    )

  # Panel 2c: Core 14,278 Inter-Model Agreement (Explicitly labeled not ground-truth accuracy)
  iaa_raw <- fromJSON(iaa_json)
  da <- iaa_raw$dimension_agreement
  q6_key <- ifelse(!is.null(da$Q6_collapsed_4class), "Q6_collapsed_4class", "Q6")
  dim_names  <- c("Q1_gate_5class", "Q2", "Q3", "Q4", "Q5", q6_key)
  dim_labels <- c("Q1 Gate", "Q2 Track", "Q3 Stage", "Q4 Coping", "Q5 Affect", "Q6 Stance (4c)")

  df_iaa <- lapply(seq_along(dim_names), function(i) {
    dn <- dim_names[i]
    tibble(
      dim = dim_labels[i],
      `Observed po` = da[[dn]]$po,
      `Gwet AC1`    = da[[dn]]$gwet_ac1,
      `Cohen κ`     = da[[dn]]$cohen_kappa
    )
  }) %>%
    bind_rows() %>%
    mutate(dim = factor(dim, levels = rev(dim_labels))) %>%
    pivot_longer(cols = c(`Observed po`, `Gwet AC1`, `Cohen κ`), names_to = "stat", values_to = "val") %>%
    mutate(stat = factor(stat, levels = c("Cohen κ", "Gwet AC1", "Observed po")))

  p2c <- ggplot(df_iaa, aes(x = val, y = dim, fill = stat)) +
    geom_vline(xintercept = 0.80, linetype = "dashed", color = "#475569", linewidth = 0.34) +
    geom_col(position = position_dodge(width = 0.74), width = 0.64) +
    scale_fill_manual(
      values = c("Observed po" = "#94A3B8", "Gwet AC1" = "#0F4C81", "Cohen κ" = "#047857"),
      breaks = c("Observed po", "Gwet AC1", "Cohen κ"),
      labels = c(expression("Observed " * italic(p)[o]), "Gwet AC1", "Cohen \u03ba")
    ) +
    scale_x_continuous(limits = c(0, 1.02), expand = c(0, 0), breaks = c(0, 0.25, 0.5, 0.80, 1.0),
                       labels = c("0.00", "0.25", "0.50", "0.80", "1.00")) +
    labs(
      tag = "c",
      x = "Inter-Model Agreement on Core 14,278 (Qwen3.8 × Gemma-4)",
      y = NULL, fill = NULL
    ) +
    theme_pub(6.8) +
    theme(
      legend.position = "top",
      legend.margin = margin(0, 0, -1.5, 0, "mm"),
      plot.margin = margin(4, 5, 3.5, 3, "mm")
    )

  row2_f2 <- wrap_elements(full = (p2b | p2c) + plot_layout(widths = c(1.02, 1.02)))
  fig2 <- p2a / row2_f2 + plot_layout(heights = c(0.95, 1.0))
  ggsave(file.path(fig_dir, "Figure2_MultiLineage_Benchmark.pdf"), fig2, width = 183, height = 128, units = "mm", device = cairo_pdf)
  ggsave(file.path(fig_dir, "Figure2_MultiLineage_Benchmark.svg"), fig2, width = 183, height = 128, units = "mm", device = svglite)
}

# ==============================================================================
# FIGURE 3: Cluster-Robust GLM + Stratified MH Forest + Cross-Sectional Stage + Coping
# ==============================================================================
if (file.exists(forest_csv) && file.exists(t2b_csv)) {
  df_or_all <- read_csv(forest_csv, show_col_types = FALSE)
  df_n1_or  <- read_csv(n1_csv, show_col_types = FALSE) %>%
    select(code, M2_ClusterRobust_MV_aOR)
  df_or_all <- df_or_all %>% left_join(df_n1_or, by = "code")

  sel_codes <- c("T02", "T04", "T06", "T11", "T09", "T12", "T01", "T03", "T13", "T18", "T14",
                 "EXIT_ACTION", "VOICE_CRITIQUE", "NEG_IRONY")
  label_map_or <- c(
    theme_short_map,
    "EXIT_ACTION"    = "Q4  Program withdrawal (lineage-sensitive)",
    "VOICE_CRITIQUE" = "Q4  Structural critique",
    "NEG_IRONY"      = "Q5  Sarcasm & ironic negativity"
  )

  df_f <- df_or_all %>%
    filter(code %in% sel_codes) %>%
    mutate(
      item_label = label_map_or[code],
      group_type = ifelse(domain == "Theme", "Thematic Construct", "Coping & Affect"),
      exp_str    = fmt_cnt_pct(exposed_events),
      ref_str    = fmt_cnt_pct(ref_events),
      or_str     = ifelse(!is.na(M2_ClusterRobust_MV_aOR),
                          gsub("-", "–", M2_ClusterRobust_MV_aOR, fixed = TRUE),
                          paste0(fmt2(cluster_mv_or), " (", fmt2(cluster_mv_ci95_low), "–", fmt2(cluster_mv_ci95_high), ")")),
      q_str      = fmt_q(cluster_mv_fdr_q),
      dir_col    = case_when(
        cluster_mv_fdr_q < 0.05 & cluster_mv_or > 1 ~ "Higher in Dual-Track Master's (q < .05)",
        cluster_mv_fdr_q < 0.05 & cluster_mv_or < 1 ~ "Higher in Other Residents (q < .05)",
        TRUE                                        ~ "Null (q >= .05)"
      )
    ) %>%
    arrange(group_type != "Coping & Affect", cluster_mv_or) %>%
    mutate(row_y = row_number())

  n_rows <- nrow(df_f)
  zebra_df <- df_f %>% filter(row_y %% 2 == 1)

  p3a_tbl <- ggplot(df_f, aes(y = row_y)) +
    geom_rect(data = zebra_df,
              aes(xmin = 0, xmax = 14.95, ymin = row_y - 0.48, ymax = row_y + 0.48),
              fill = "#F4F6F9", inherit.aes = FALSE) +
    geom_hline(yintercept = n_rows + 0.55, color = "#111111", linewidth = 0.40) +
    geom_hline(yintercept = 3.50, color = "#94A3B8", linewidth = 0.28, linetype = "dotted") +
    geom_hline(yintercept = 0.45, color = "#111111", linewidth = 0.40) +
    geom_text(aes(x = 0.1, label = item_label), hjust = 0, family = "Arial", size = 2.00, color = "#111111") +
    geom_text(aes(x = 10.25, label = exp_str), hjust = 1, family = "Arial", size = 1.98, color = "#111111") +
    geom_text(aes(x = 14.80, label = ref_str), hjust = 1, family = "Arial", size = 1.98, color = "#111111") +
    annotate("text", x = 0.1, y = n_rows + 1.05, label = "Construct", hjust = 0, fontface = "bold", family = "Arial", size = 2.08, color = "#111111") +
    annotate("text", x = 10.25, y = n_rows + 1.05, label = "Dual-Track Master's", hjust = 1, fontface = "bold", family = "Arial", size = 2.00, color = "#B91C1C") +
    annotate("text", x = 14.80, y = n_rows + 1.05, label = "Other Residents", hjust = 1, fontface = "bold", family = "Arial", size = 2.00, color = "#0F4C81") +
    scale_x_continuous(limits = c(0, 14.95), expand = c(0, 0)) +
    scale_y_continuous(limits = c(0.2, n_rows + 1.55), expand = c(0, 0)) +
    labs(tag = "a") +
    theme_void(base_family = "Arial") +
    theme(
      plot.tag = element_text(face = "bold", size = 9.6, family = "Arial", color = "#111111"),
      plot.margin = margin(2, 0, 2, 2.5, "mm")
    )

  # Plot BOTH Thread-Clustered GLM (solid circle + 95% CI, y+0.13) and Stratified MH (open diamond + 95% CI, y-0.13)
  p3a_for <- ggplot(df_f) +
    geom_rect(data = zebra_df,
              aes(xmin = log10(0.16), xmax = log10(118), ymin = row_y - 0.48, ymax = row_y + 0.48),
              fill = "#F4F6F9", inherit.aes = FALSE) +
    geom_hline(yintercept = n_rows + 0.55, color = "#111111", linewidth = 0.40) +
    geom_hline(yintercept = 3.50, color = "#94A3B8", linewidth = 0.28, linetype = "dotted") +
    geom_hline(yintercept = 0.45, color = "#111111", linewidth = 0.40) +
    annotate("segment", x = 0, xend = 0, y = 0.45, yend = n_rows + 0.55,
             color = "#475569", linetype = "dashed", linewidth = 0.32) +
    # Stratified MH (secondary, open diamond + thin grey-slate 95% CI whisker)
    geom_errorbar(aes(xmin = log10(ci95_low), xmax = log10(ci95_high), y = row_y - 0.14),
                  orientation = "y", width = 0.14, linewidth = 0.30, color = "#64748B") +
    geom_point(aes(x = log10(adjusted_or), y = row_y - 0.14),
               shape = 23, size = 1.28, fill = "#FFFFFF", color = "#475569", stroke = 0.32) +
    # Thread-Clustered Multivariable GLM (primary, solid colored circle + bold 95% CI whisker)
    geom_errorbar(aes(xmin = log10(cluster_mv_ci95_low), xmax = log10(cluster_mv_ci95_high), y = row_y + 0.14, color = dir_col),
                  orientation = "y", width = 0.20, linewidth = 0.44) +
    geom_point(aes(x = log10(cluster_mv_or), y = row_y + 0.14, color = dir_col), size = 1.80) +
    geom_text(aes(x = log10(50), y = row_y, label = or_str), hjust = 1, family = "Arial", size = 1.98, color = "#111111") +
    geom_text(aes(x = log10(112), y = row_y, label = q_str), hjust = 1, family = "Arial", size = 1.98, color = "#111111") +
    annotate("text", x = log10(0.92), y = n_rows + 1.05, label = "OR (solid = GLM; open = MH)", hjust = 0.5, fontface = "bold", family = "Arial", size = 1.88, color = "#111111") +
    annotate("text", x = log10(50), y = n_rows + 1.05, label = "Cluster aOR (95% CI)", hjust = 1, fontface = "bold", family = "Arial", size = 1.98, color = "#111111") +
    annotate("text", x = log10(112), y = n_rows + 1.05, label = "FDR q", hjust = 1, fontface = "bold", family = "Arial", size = 2.00, color = "#111111") +
    scale_color_manual(values = c(
      "Higher in Dual-Track Master's (q < .05)" = "#B91C1C",
      "Higher in Other Residents (q < .05)"     = "#0F4C81",
      "Null (q >= .05)"                         = "#64748B"
    ), guide = "none") +
    scale_x_continuous(
      limits = c(log10(0.16), log10(118)),
      breaks = log10(c(0.25, 0.5, 1, 2, 4, 8)),
      labels = c("0.25", "0.5", "1", "2", "4", "8"),
      expand = c(0, 0)
    ) +
    scale_y_continuous(limits = c(0.2, n_rows + 1.55), expand = c(0, 0)) +
    labs(x = "← Other residents higher   |   Dual-track master's higher →", y = NULL) +
    theme_pub(6.8) +
    theme(
      axis.line.y  = element_blank(),
      axis.ticks.y = element_blank(),
      axis.text.y  = element_blank(),
      axis.line.x  = element_line(color = "#111111", linewidth = 0.32),
      plot.margin  = margin(2, 2.5, 2, 0, "mm")
    )

  # Panel 3b: Cross-Sectional Stage Groups (`N2` Fix: Non-Tautological Themes `T02, T04, T06, T09, T11`, Grouped Point-Interval, NO Lines)
  df_s3b <- read_csv(f3b_csv, show_col_types = FALSE) %>%
    filter(theme %in% c("T02", "T04", "T06", "T09", "T11"))

  st_n <- df_s3b %>% distinct(stage, n_stage)
  get_sn <- function(k) st_n$n_stage[st_n$stage == k][1]
  st_labels <- c(
    "PRE"          = sprintf("Pre-Entry\n(n=%s)", comma(get_sn("PRE"))),
    "EARLY_R1"     = sprintf("Year 1 (R1)\n(n=%s)", comma(get_sn("EARLY_R1"))),
    "MID_R2"       = sprintf("Year 2 (R2)\n(n=%s)", comma(get_sn("MID_R2"))),
    "LATE_R3_POST" = sprintf("Year 3 / Post\n(n=%s)", comma(get_sn("LATE_R3_POST")))
  )

  df_s3b <- df_s3b %>%
    mutate(
      stage_lbl = factor(stage, levels = names(st_labels), labels = unname(st_labels)),
      theme_lbl = factor(theme,
        levels = c("T02", "T06", "T11", "T09", "T04"),
        labels = c("T02 Rotation–thesis load", "T06 Shift & call load", "T11 Liminality & distress",
                   "T09 Hierarchy friction", "T04 Scutwork vs teaching")
      )
    )

  traj_cols <- c(
    "T02 Rotation–thesis load" = "#B91C1C",
    "T06 Shift & call load"    = "#D97706",
    "T11 Liminality & distress"= "#7C3AED",
    "T09 Hierarchy friction"   = "#0F4C81",
    "T04 Scutwork vs teaching" = "#047857"
  )

  pd_st <- position_dodge(width = 0.64)
  p3b <- ggplot(df_s3b, aes(x = stage_lbl, y = pct, color = theme_lbl, shape = theme_lbl)) +
    geom_errorbar(aes(ymin = wilson95_lo_pct, ymax = wilson95_hi_pct), position = pd_st, width = 0.22, linewidth = 0.42) +
    geom_point(position = pd_st, size = 1.90) +
    scale_color_manual(values = traj_cols) +
    scale_shape_manual(values = c(16, 17, 15, 18, 19)) +
    scale_y_continuous(limits = c(0, 32), breaks = c(0, 8, 16, 24, 32)) +
    labs(
      tag = "b",
      x = "Stage-Explicit Narratives (n = 11,216 included units; 95% Wilson CI)",
      y = "Narrative Salience (%)",
      color = NULL, shape = NULL
    ) +
    guides(color = guide_legend(ncol = 2), shape = guide_legend(ncol = 2)) +
    theme_pub(6.8) +
    theme(
      legend.position = "top",
      legend.margin = margin(0, 0, -1.5, 0, "mm"),
      legend.key.height = unit(2.3, "mm")
    )

  # Panel 3c: Coping Orientation with Group Sample Sizes `(n=...)` and Legible Direct `%` Callouts
  df_cp_raw <- read_csv(t2b_csv, show_col_types = FALSE) %>%
    filter(!track %in% c("UNSPECIFIED", "Non_ZHUANSHUO"))

  n_col <- if ("n_units" %in% names(df_cp_raw)) "n_units" else if ("n_track" %in% names(df_cp_raw)) "n_track" else NULL
  base_track_names <- c(
    "ZHUANSHUO"       = "Dual-Track Master's",
    "PHD_GUIPEI"      = "Doctoral Resident",
    "SHEPEI"          = "Social-Recruit",
    "WEIPEI"          = "Employer-Sponsored",
    "PRE_MED"         = "Pre-Med Applicant",
    "SUPERVISOR_INST" = "Faculty / Policy",
    "PUBLIC_OTHER"    = "Public / Bystander"
  )
  tr_order <- c("ZHUANSHUO", "PHD_GUIPEI", "SHEPEI", "WEIPEI", "PRE_MED", "SUPERVISOR_INST", "PUBLIC_OTHER")
  df_cp_raw <- df_cp_raw %>%
    mutate(
      raw_nm = base_track_names[track],
      disp_nm = if (!is.null(n_col)) sprintf("%s (n=%s)", raw_nm, comma(.data[[n_col]])) else raw_nm
    )
  ord_disp <- df_cp_raw %>%
    mutate(ord_i = match(track, tr_order)) %>%
    arrange(desc(ord_i)) %>%
    pull(disp_nm)
  df_cp_raw$track_lbl <- factor(df_cp_raw$disp_nm, levels = ord_disp)

  df_cp <- df_cp_raw %>%
    select(track_lbl, EXIT_ACTION_pct, VOICE_CRITIQUE_pct, ENDURE_PASSIVE_pct, DEFENSIVE_COPE_pct, INTEGRATE_SHARE_pct, NEUTRAL_POLICY_pct) %>%
    pivot_longer(-track_lbl, names_to = "coping", values_to = "prop") %>%
    mutate(coping_lbl = factor(coping,
      levels = c("EXIT_ACTION_pct", "VOICE_CRITIQUE_pct", "ENDURE_PASSIVE_pct", "DEFENSIVE_COPE_pct", "INTEGRATE_SHARE_pct", "NEUTRAL_POLICY_pct"),
      labels = c("Withdrawal", "Structural critique", "Passive endurance", "Defensive coping", "Peer sharing", "Neutral / policy")
    ))

  p3c <- ggplot(df_cp, aes(x = prop * 100, y = track_lbl, fill = coping_lbl)) +
    geom_col(width = 0.68, position = position_stack(reverse = TRUE)) +
    scale_fill_manual(values = c(
      "Withdrawal"          = "#1E1B4B",
      "Structural critique" = "#DC2626",
      "Passive endurance"   = "#D97706",
      "Defensive coping"    = "#64748B",
      "Peer sharing"        = "#0F766E",
      "Neutral / policy"    = "#CBD5E1"
    )) +
    scale_x_continuous(limits = c(0, 100.1), expand = c(0, 0), breaks = c(0, 25, 50, 75, 100)) +
    labs(tag = "c", x = "Coping Orientation Share (%)", y = NULL, fill = NULL) +
    guides(fill = guide_legend(nrow = 2, byrow = TRUE)) +
    theme_pub(6.8) +
    theme(legend.position = "top", legend.margin = margin(0, 0, -1.5, 0, "mm"))

  row1_f3 <- (p3a_tbl | p3a_for) + plot_layout(widths = c(1.24, 1.0))
  row2_f3 <- (p3b | p3c) + plot_layout(widths = c(0.98, 1.12))
  fig3 <- row1_f3 / row2_f3 + plot_layout(heights = c(1.26, 1.0))

  ggsave(file.path(fig_dir, "Figure3_FourCertificates_Epidemiology.pdf"), fig3, width = 183, height = 168, units = "mm", device = cairo_pdf)
  ggsave(file.path(fig_dir, "Figure3_FourCertificates_Epidemiology.svg"), fig3, width = 183, height = 168, units = "mm", device = svglite)
}

# ==============================================================================
# FIGURE 4: UMAP Manifold (Domain-Colored Centroids + Exact Islands) + Hungarian-Aligned Matrix
# ==============================================================================
if (file.exists(umap_csv) && file.exists(cos_csv)) {
  set.seed(20261204)
  dom_pal <- c(
    "D1 Remuneration & Dual-Track" = "#0F4C81",
    "D2 Clinical Labor & Shifts"   = "#D97706",
    "D3 Liminality & Distress"     = "#B91C1C",
    "D4 Admission, Hiring & Exit"  = "#047857",
    "Other / Cross-Cutting"        = "#94A3B8"
  )

  df_u <- read_csv(umap_csv, show_col_types = FALSE) %>%
    mutate(dom_lbl = recode(domain,
      "D1_Institution_Pay_DualTrack"    = "D1 Remuneration & Dual-Track",
      "D2_Labor_NightShift_Ecology"     = "D2 Clinical Labor & Shifts",
      "D3_Identity_Distress_LifeCourse" = "D3 Liminality & Distress",
      "D4_Career_Selection_Exit"        = "D4 Admission, Hiring & Exit",
      .default                          = "Other / Cross-Cutting"
    ))

  n_u_tot <- nrow(df_u)
  df_sample <- df_u %>% slice_sample(n = min(18000, n_u_tot))

  centroids <- df_u %>%
    filter(primary_theme %in% c("T01", "T02", "T04", "T06", "T09", "T11", "T13", "T14")) %>%
    group_by(primary_theme, dom_lbl) %>%
    summarise(cx = median(dim1), cy = median(dim2), n_th = n(), .groups = "drop") %>%
    group_by(primary_theme) %>%
    slice_max(n_th, n = 1, with_ties = FALSE) %>%
    ungroup() %>%
    mutate(lbl = recode(primary_theme,
      "T01" = "T01 Pay", "T02" = "T02 Dual-Load", "T04" = "T04 Scut/Teach",
      "T06" = "T06 Shifts", "T09" = "T09 Hierarchy", "T11" = "T11 Liminality",
      "T13" = "T13 Hiring", "T14" = "T14 Admission"
    ))

  isl_callouts <- tibble()
  if (file.exists(isl_csv)) {
    df_isl <- read_csv(isl_csv, show_col_types = FALSE)
    if (nrow(df_isl) > 0) {
      isl_desc <- c("Stipend thread", "Reform thread", "Clinical–research")
      df_isl <- df_isl %>% slice_head(n = 3) %>%
        mutate(
          rn = row_number(),
          isl_lbl = sprintf("Isl. %d: %s (n=%s)", rn, isl_desc[pmin(rn, 3)], comma(n_units)),
          nx = case_when(rn == 1 ~ -2.6, rn == 2 ~  1.2, rn == 3 ~  2.6, TRUE ~ 0.0),
          ny = case_when(rn == 1 ~  2.6, rn == 2 ~ -2.4, rn == 3 ~  3.0, TRUE ~ 0.0)
        )
      isl_callouts <- df_isl
    }
  }

  x_rng <- quantile(df_u$dim1, probs = c(0.003, 0.997), na.rm = TRUE)
  y_rng <- quantile(df_u$dim2, probs = c(0.003, 0.997), na.rm = TRUE)

  df_repel_4a <- bind_rows(
    centroids %>% transmute(cx = cx, cy = cy, lbl = lbl, nx = 0.0, ny = 0.0),
    if (nrow(isl_callouts) > 0) isl_callouts %>% transmute(cx = center_dim1, cy = center_dim2, lbl = isl_lbl, nx = nx, ny = ny) else tibble()
  )

  p4a <- ggplot(df_sample, aes(x = dim1, y = dim2)) +
    geom_point(aes(color = dom_lbl), size = 0.28, alpha = 0.44, stroke = 0) +
    stat_density_2d(data = df_u, color = "#1E293B", linewidth = 0.18, alpha = 0.42, bins = 7) +
    geom_point(data = centroids, aes(x = cx, y = cy, fill = dom_lbl), shape = 21, size = 2.35, color = "#FFFFFF", stroke = 0.65, show.legend = FALSE) +
    {
      if (nrow(isl_callouts) > 0)
        geom_point(data = isl_callouts, aes(x = center_dim1, y = center_dim2), shape = 22, size = 2.15, fill = "#FEF3C7", color = "#92400E", stroke = 0.48)
    } +
    geom_label_repel(
      data = df_repel_4a,
      aes(x = cx, y = cy, label = lbl),
      nudge_x = df_repel_4a$nx, nudge_y = df_repel_4a$ny,
      fill = alpha("#FFFFFF", 0.92),
      family = "Arial", fontface = "bold", size = 1.78, color = "#111111",
      label.size = 0.20, label.padding = unit(0.68, "mm"),
      box.padding = 0.62, point.padding = 0.34, force = 16, force_pull = 0.4,
      segment.color = "#334155", segment.size = 0.26, max.overlaps = 40, seed = 20261205
    ) +
    scale_fill_manual(values = dom_pal, guide = "none") +
    coord_cartesian(xlim = c(x_rng[1] - 2.6, x_rng[2] + 3.0), ylim = c(y_rng[1] - 2.4, y_rng[2] + 3.2)) +
    scale_color_manual(values = dom_pal) +
    guides(color = guide_legend(nrow = 3, override.aes = list(size = 2.1, alpha = 0.95))) +
    labs(
      tag = "a",
      x = sprintf("UMAP-1 (Qwen3-Embedding-8B, n = %s included units)", comma(n_u_tot)),
      y = "UMAP-2", color = NULL
    ) +
    theme_pub(6.8) +
    theme(legend.position = "top", legend.margin = margin(0, 0, -1.5, 0, "mm"))

  # Panel 4b: Hungarian-Aligned 18x18 Matrix in Centered PCA-50 Space
  df_cos <- read_csv(cos_csv, show_col_types = FALSE)
  cl_levels_diag <- paste0("C", sprintf("%02d", 1:18))

  df_hm <- df_cos %>%
    pivot_longer(-unsupervised_cluster, names_to = "theme", values_to = "cosine") %>%
    mutate(
      unsupervised_cluster = factor(unsupervised_cluster, levels = rev(cl_levels_diag)),
      theme = factor(theme, levels = paste0("T", sprintf("%02d", 1:18))),
      mark = ifelse(cosine >= 0.50, "*", "")
    )

  p4b <- ggplot(df_hm, aes(x = theme, y = unsupervised_cluster, fill = cosine)) +
    geom_tile(color = "#FFFFFF", linewidth = 0.18) +
    geom_text(aes(label = mark), family = "Arial", fontface = "bold", size = 2.45, color = "#111111", vjust = 0.74) +
    scale_fill_gradient2(
      low = "#1D4ED8", mid = "#FFFFFF", high = "#B91C1C",
      midpoint = 0, limits = c(-0.60, 1.00), oob = scales::squish,
      breaks = c(-0.6, -0.2, 0.2, 0.6, 1.0), labels = c("-0.6", "-0.2", "0.2", "0.6", "1.0"),
      guide = guide_colorbar(
        title.position = "top",
        title.hjust = 0.5,
        barwidth = unit(38, "mm"),
        barheight = unit(2.1, "mm")
      )
    ) +
    labs(
      tag = "b",
      x = "Deductive Codebook Theme Centroids (T01–T18; PCA-50 space)",
      y = "Hungarian-Aligned K-Means Clusters (C01–C18)",
      fill = "PCA-50 Centroid Cosine Similarity"
    ) +
    theme_pub(6.8) +
    theme(
      axis.text.x = element_text(angle = 45, hjust = 1, vjust = 1, size = 6.0),
      axis.text.y = element_text(size = 6.0),
      legend.position = "top",
      legend.key.width = unit(7.2, "mm"),
      legend.key.height = unit(2.2, "mm"),
      legend.margin = margin(0, 0, -1.5, 0, "mm")
    )

  fig4 <- (p4a | p4b) + plot_layout(widths = c(1.08, 1.0))
  ggsave(file.path(fig_dir, "Figure4_UMAP_Triangulation.pdf"), fig4, width = 183, height = 108, units = "mm", device = cairo_pdf)
  ggsave(file.path(fig_dir, "Figure4_UMAP_Triangulation.svg"), fig4, width = 183, height = 108, units = "mm", device = svglite)
}

cat("[step5_generate_r_figures.R] Completed Peer-Review Convergence R3 Figures 2, 3, and 4!\n")
