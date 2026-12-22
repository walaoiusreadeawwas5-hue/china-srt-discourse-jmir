# ==============================================================================
# BMC Medical Education Streamlined Publication Figures (183 mm Full-Page Width):
#   - Figure 2: Two-Round Physician Benchmark, Four-Pathway Discrimination (100%),
#               Unstated-Track Abstention, Crisis Audit & Full-Corpus Agreement
#   - Figure 3: Streamlined Single-Estimator Modified Poisson (`aPR`) Forest Plot
#               Across 13 Core Residency Outcomes (`n = 3,092` Dual-Concordant),
#               Cross-Sectional Training Stages (`n = 11,099`), & Coping Shares
#   - Figure S1: Mean-Centered 4,096-d Semantic Manifold UMAP & Cluster Alignment
#                (Zero raw codebook tags in axis titles!)
# ==============================================================================

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(dplyr)
  library(tidyr)
  library(readr)
  library(scales)
  library(svglite)
})

args <- commandArgs(trailingOnly = TRUE)
script_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
default_root <- if (length(script_arg) > 0) dirname(dirname(normalizePath(sub("^--file=", "", script_arg[1])))) else "."
base_dir <- ifelse(length(args) >= 1, args[1], default_root)

bmc_dir <- file.path(base_dir, "post_g4_manuscript_pipeline/outputs/bmc_med_educ")
hrh_dir <- file.path(base_dir, "post_g4_manuscript_pipeline/outputs/shared_aggregates")
fig_dir <- file.path(bmc_dir, "figures_raw_r")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)

f2a_csv  <- file.path(bmc_dir, "fig2a_bmc_pathway_and_benchmark.csv")
f2b_csv  <- file.path(hrh_dir, "fig2b_modality_and_crisis.csv")
f2c_csv  <- file.path(hrh_dir, "fig2c_full66727_iaa.csv")
f3a_csv  <- file.path(bmc_dir, "table2_bmc_core13_apr.csv")
f3b_csv  <- file.path(bmc_dir, "fig3b_bmc_stage_salience.csv")
f3c_csv  <- file.path(bmc_dir, "fig3c_bmc_coping_shares.csv")
umap_csv <- file.path(hrh_dir, "umap_triangulation/umap_coords_included.csv")
isl_csv  <- file.path(hrh_dir, "umap_triangulation/umap_outer_islands_annotations.csv")
cos_csv  <- file.path(hrh_dir, "umap_triangulation/cluster_vs_codebook_cosine_matrix.csv")

theme_pub <- function(base_size = 7.0) {
  theme_classic(base_size = base_size, base_family = "Arial") +
    theme(
      plot.background   = element_rect(fill = "#FFFFFF", color = NA),
      panel.background  = element_rect(fill = "#FFFFFF", color = NA),
      axis.line         = element_line(color = "#111111", linewidth = 0.34),
      axis.ticks        = element_line(color = "#111111", linewidth = 0.30),
      axis.ticks.length = unit(1.05, "mm"),
      axis.text         = element_text(color = "#111111", size = base_size - 0.5),
      axis.title        = element_text(color = "#111111", size = base_size, face = "bold"),
      axis.title.y      = element_text(margin = margin(r = 4.5)),
      axis.title.x      = element_text(margin = margin(t = 3.5)),
      legend.background = element_rect(fill = "transparent", color = NA),
      legend.key        = element_rect(fill = "transparent", color = NA),
      legend.key.size   = unit(2.7, "mm"),
      legend.text       = element_text(color = "#111111", size = base_size - 0.45),
      legend.title      = element_text(color = "#111111", size = base_size - 0.2, face = "bold"),
      strip.background  = element_blank(),
      strip.text        = element_text(face = "bold", size = base_size - 0.05, color = "#111111"),
      plot.tag          = element_text(face = "bold", size = 9.6, family = "Arial", color = "#111111"),
      plot.margin       = margin(3.5, 4.5, 3.5, 3.5, "mm")
    )
}

# ==============================================================================
# FIGURE 2: Benchmark & Four-Pathway Classification Accuracy Validation
# ==============================================================================
if (file.exists(f2a_csv) && file.exists(f2b_csv) && file.exists(f2c_csv)) {
  df_2a <- read_csv(f2a_csv, show_col_types = FALSE)
  coder_lvls <- rev(c(
    "Two blinded physicians",
    "Dual-concordant (reasoning + Gemma-4)",
    "Dual-concordant (Qwen3.8 + Gemma-4)",
    "Qwen3.8-27B (single coder)",
    "Gemma-4-31B-IT (single coder)"
  ))
  df_2a$label <- factor(df_2a$coder, levels = coder_lvls)

  m_lvls <- c(
    "Eligibility\ngate AC1",
    "Theme\nmicro-F1",
    "Four-pathway\naccuracy",
    "Unstated-track\nabstention",
    "Coping\nmacro-F1"
  )

  mk2 <- function(vc, lc, hc, ml) {
    tibble(
      label      = df_2a$label,
      group      = df_2a$group,
      metric_lbl = ml,
      score      = as.numeric(df_2a[[vc]]),
      ci_lo      = as.numeric(df_2a[[lc]]),
      ci_hi      = as.numeric(df_2a[[hc]])
    )
  }
  df_2a_long <- bind_rows(
    mk2("gate_ac1", "gate_lo", "gate_hi", m_lvls[1]),
    mk2("theme_f1", "theme_lo", "theme_hi", m_lvls[2]),
    mk2("pathway_disc", "pdisc_lo", "pdisc_hi", m_lvls[3]),
    mk2("unspec_abstain", "uabs_lo", "uabs_hi", m_lvls[4]),
    mk2("coping_f1", "cop_lo", "cop_hi", m_lvls[5])
  ) %>%
    mutate(
      metric_lbl = factor(metric_lbl, levels = m_lvls),
      group = factor(group, levels = c("Physician benchmark", "Dual-family concordant", "Individual model"))
    )

  pal_2a <- c(
    "Physician benchmark"    = "#111111",
    "Dual-family concordant" = "#B91C1C",
    "Individual model"       = "#0F4C81"
  )

  p2a <- ggplot(df_2a_long, aes(x = score, y = label, color = group)) +
    geom_vline(xintercept = 0.80, linetype = "dotted", color = "#94A3B8", linewidth = 0.34) +
    geom_errorbar(
      data = df_2a_long %>% filter(!is.na(ci_lo) & !is.na(ci_hi)),
      aes(xmin = ci_lo, xmax = ci_hi),
      orientation = "y", width = 0.20, linewidth = 0.48
    ) +
    geom_point(shape = 19, size = 2.15) +
    facet_wrap(~metric_lbl, nrow = 1) +
    scale_color_manual(values = pal_2a) +
    scale_x_continuous(
      limits = c(0.50, 1.03),
      breaks = c(0.60, 0.80, 1.00),
      labels = c("0.6", "0.8", "1.0")
    ) +
    labs(
      tag = "a",
      x = "Locked dual-physician test benchmark score (n = 320; 95% CI)",
      y = NULL, color = NULL
    ) +
    theme_pub(6.9) +
    theme(
      legend.position = "top",
      legend.margin = margin(0, 0, 1, 0, "mm"),
      panel.spacing.x = unit(2.6, "mm"),
      axis.text.x = element_text(size = 6.3)
    )

  coder_labels_2b <- c(
    M3_Gemma4_31B = "Gemma-4-31B-IT",
    M2_Q8_nothink = "Qwen3.8-27B (standard)",
    M2_Q8_think   = "Qwen3.8-27B (reasoning)"
  )
  df_2b <- read_csv(f2b_csv, show_col_types = FALSE) %>%
    filter(model_run %in% names(coder_labels_2b)) %>%
    mutate(label = factor(recode(model_run, !!!coder_labels_2b), levels = unname(coder_labels_2b)))

  df_2b_long <- bind_rows(
    tibble(label = df_2b$label, metric = "Weighted gate AC1", val = df_2b$weighted_gate_ac1 * 100, lo = df_2b$weighted_gate_ac1_lo * 100, hi = df_2b$weighted_gate_ac1_hi * 100),
    tibble(label = df_2b$label, metric = "Weighted theme F1", val = df_2b$weighted_theme_f1 * 100, lo = df_2b$weighted_theme_f1_lo * 100, hi = df_2b$weighted_theme_f1_hi * 100),
    tibble(label = df_2b$label, metric = "Crisis retention (n = 37)", val = df_2b$s2_pct, lo = df_2b$s2_lo_pct, hi = df_2b$s2_hi_pct)
  ) %>%
    mutate(metric = factor(metric, levels = c("Crisis retention (n = 37)", "Weighted theme F1", "Weighted gate AC1")))

  pd_2b <- position_dodge(width = 0.68)
  p2b <- ggplot(df_2b_long, aes(x = val, y = label, fill = metric)) +
    geom_vline(xintercept = 80, linetype = "dashed", color = "#64748B", linewidth = 0.32) +
    geom_col(position = pd_2b, width = 0.58) +
    geom_errorbar(aes(xmin = lo, xmax = hi), position = pd_2b, orientation = "y", width = 0.20, linewidth = 0.36, color = "#111111") +
    scale_fill_manual(
      values = c(
        "Weighted gate AC1"        = "#0F4C81",
        "Weighted theme F1"        = "#047857",
        "Crisis retention (n = 37)"= "#B91C1C"
      ),
      breaks = c("Weighted gate AC1", "Weighted theme F1", "Crisis retention (n = 37)")
    ) +
    scale_x_continuous(limits = c(0, 105), expand = c(0, 0), breaks = c(0, 25, 50, 80, 100)) +
    guides(fill = guide_legend(nrow = 2, byrow = TRUE)) +
    labs(tag = "b", x = "Modality-weighted score or retention (%; 95% CI)", y = NULL, fill = NULL) +
    theme_pub(6.8) +
    theme(legend.position = "top", legend.margin = margin(0, 0, 1, 0, "mm"), plot.margin = margin(3.5, 4.0, 3.0, 3.5, "mm"))

  df_iaa <- read_csv(f2c_csv, show_col_types = FALSE) %>%
    mutate(
      dim = recode(dim,
        "Q1 Gate (5c)"   = "Eligibility gate (5 classes)",
        "Q2 Track (8c)"  = "Speaker pathway (8 classes)",
        "Q3 Stage (6c)"  = "Training stage (6 classes)",
        "Q4 Coping (6c)" = "Coping orientation (6 classes)",
        "Q5 Affect (5c)" = "Affective tone (5 classes)",
        "Q6 Stance (4c)" = "Comment stance (4 classes)"
      ),
      dim = factor(dim, levels = rev(dim))
    ) %>%
    pivot_longer(cols = c(po, gwet_ac1, cohen_kappa), names_to = "stat", values_to = "val") %>%
    mutate(stat = factor(stat, levels = c("cohen_kappa", "gwet_ac1", "po")))

  p2c <- ggplot(df_iaa, aes(x = val, y = dim, fill = stat)) +
    geom_vline(xintercept = 0.80, linetype = "dashed", color = "#475569", linewidth = 0.34) +
    geom_col(position = position_dodge(width = 0.74), width = 0.64) +
    scale_fill_manual(
      values = c("po" = "#94A3B8", "gwet_ac1" = "#0F4C81", "cohen_kappa" = "#047857"),
      breaks = c("po", "gwet_ac1", "cohen_kappa"),
      labels = c("Observed agreement", "Gwet AC1", "Cohen \u03ba")
    ) +
    scale_x_continuous(limits = c(0, 1.02), expand = c(0, 0), breaks = c(0, 0.25, 0.5, 0.80, 1.0),
                       labels = c("0.00", "0.25", "0.50", "0.80", "1.00")) +
    labs(tag = "c", x = "Qwen3.8–Gemma-4 agreement (N = 66,727)", y = NULL, fill = NULL) +
    theme_pub(6.8) +
    theme(legend.position = "top", legend.margin = margin(0, 0, 1, 0, "mm"), plot.margin = margin(3.5, 6.5, 3.0, 3.0, "mm"))

  row2_f2 <- (p2b | p2c) + plot_layout(widths = c(1.02, 1.06))
  fig2 <- p2a / row2_f2 + plot_layout(heights = c(1.55, 1.0))
  ggsave(file.path(fig_dir, "Figure2_BMC_Pathway_Validation.pdf"), fig2, width = 183, height = 128, units = "mm", device = cairo_pdf)
  ggsave(file.path(fig_dir, "Figure2_BMC_Pathway_Validation.svg"), fig2, width = 183, height = 128, units = "mm", device = svglite)
}

# ==============================================================================
# FIGURE 3: Streamlined Single-Estimator `aPR` Forest (n = 3,092), Stages & Coping
# ==============================================================================
if (file.exists(f3a_csv) && file.exists(f3b_csv) && file.exists(f3c_csv)) {
  df_raw3a <- read_csv(f3a_csv, show_col_types = FALSE)
  plain_names <- c(
    "T02"            = "Rotation–thesis dual load",
    "T04"            = "Ward scutwork vs teaching",
    "T06"            = "Work hours & overnight call",
    "T09"            = "Supervisory & ward friction",
    "T11"            = "Dual-identity liminal distress",
    "T12"            = "Clinical skill growth",
    "T01"            = "Stipend & equal-pay gap",
    "T03"            = "Licensing & graduation exams",
    "T13"            = "Post-training hiring barriers",
    "T18"            = "Financial & life-course delay",
    "VOICE_CRITIQUE" = "Public structural critique",
    "EXIT_ACTION"    = "Program withdrawal",
    "NEG_IRONY"      = "Sarcasm & ironic negativity"
  )

  df_f <- df_raw3a %>%
    mutate(
      item_label = plain_names[code],
      group_type = ifelse(grepl("^T", code), "Stressor", "Coping"),
      q_num      = ifelse(apr_fdr_q == "<.001", 0.0001, suppressWarnings(as.numeric(apr_fdr_q))),
      dir_col    = case_when(
        q_num < 0.05 & apr_num > 1 ~ "Higher in Dual-Track Master's",
        q_num < 0.05 & apr_num < 1 ~ "Higher in Other Pathways",
        TRUE                       ~ "Shared / Null"
      ),
      sub_str = sprintf("%s / %s / %s", sub("%$", "", shepei_pct), sub("%$", "", weipei_pct), sub("%$", "", phd_pct))
    ) %>%
    arrange(group_type != "Coping", apr_num) %>%
    mutate(row_y = row_number())

  n_rows <- nrow(df_f)
  forest_y <- scale_y_continuous(limits = c(0.2, n_rows + 1.75), expand = c(0, 0))
  zebra_df <- df_f %>% filter(row_y %% 2 == 1)
  forest_text_size <- 2.12
  forest_hdr_size  <- 2.18
  left_margin_3 <- 2.2

  p3a_tbl <- ggplot(df_f, aes(y = row_y)) +
    geom_rect(data = zebra_df, aes(xmin = 0, xmax = 16.5, ymin = row_y - 0.48, ymax = row_y + 0.48),
              fill = "#F4F6F9", inherit.aes = FALSE) +
    geom_hline(yintercept = n_rows + 0.55, color = "#111111", linewidth = 0.40) +
    geom_hline(yintercept = 3.50, color = "#94A3B8", linewidth = 0.28, linetype = "dotted") +
    geom_hline(yintercept = 0.45, color = "#111111", linewidth = 0.40) +
    geom_text(aes(x = 0.08, label = item_label), hjust = 0, family = "Arial", size = forest_text_size, color = "#111111") +
    geom_text(aes(x = 11.75, label = zs_n_pct), hjust = 1, family = "Arial", size = forest_text_size, color = "#111111") +
    geom_text(aes(x = 16.38, label = other_n_pct), hjust = 1, family = "Arial", size = forest_text_size, color = "#111111") +
    annotate("text", x = 0.08, y = n_rows + 1.13, label = "Residency outcome", hjust = 0, fontface = "bold", family = "Arial", size = forest_hdr_size, color = "#111111") +
    annotate("text", x = 11.75, y = n_rows + 1.13, label = "Dual-track master’s", hjust = 1, fontface = "bold", family = "Arial", size = forest_hdr_size, color = "#B91C1C") +
    annotate("text", x = 16.38, y = n_rows + 1.13, label = "Other pathways", hjust = 1, fontface = "bold", family = "Arial", size = forest_hdr_size, color = "#0F4C81") +
    scale_x_continuous(limits = c(0, 16.5), expand = c(0, 0)) +
    forest_y +
    labs(tag = "a") +
    theme_void(base_family = "Arial") +
    theme(
      plot.tag = element_text(face = "bold", size = 9.6, family = "Arial", color = "#111111"),
      plot.margin = margin(2, 0, 2, left_margin_3, "mm")
    )

  p3a_for <- ggplot(df_f) +
    geom_rect(data = zebra_df, aes(xmin = log10(0.16), xmax = log10(7.2), ymin = row_y - 0.48, ymax = row_y + 0.48),
              fill = "#F4F6F9", inherit.aes = FALSE) +
    geom_hline(yintercept = n_rows + 0.55, color = "#111111", linewidth = 0.40) +
    geom_hline(yintercept = 3.50, color = "#94A3B8", linewidth = 0.28, linetype = "dotted") +
    geom_hline(yintercept = 0.45, color = "#111111", linewidth = 0.40) +
    annotate("segment", x = 0, xend = 0, y = 0.45, yend = n_rows + 0.55,
             color = "#475569", linetype = "dashed", linewidth = 0.34) +
    geom_errorbar(aes(xmin = log10(apr_lo), xmax = log10(apr_hi), y = row_y, color = dir_col),
                  orientation = "y", width = 0.20, linewidth = 0.50) +
    geom_point(aes(x = log10(apr_num), y = row_y, color = dir_col), size = 1.85) +
    annotate("text", x = log10(1.1), y = n_rows + 1.13,
             label = "Modified Poisson aPR", fontface = "bold",
             family = "Arial", size = forest_hdr_size, color = "#111111") +
    scale_color_manual(values = c(
      "Higher in Dual-Track Master's" = "#B91C1C",
      "Higher in Other Pathways"      = "#0F4C81",
      "Shared / Null"                 = "#64748B"
    ), guide = "none") +
    scale_x_continuous(
      limits = c(log10(0.16), log10(7.2)),
      breaks = log10(c(0.25, 0.5, 1, 2, 4)),
      labels = c("0.25", "0.5", "1", "2", "4"),
      expand = c(0, 0)
    ) +
    forest_y +
    labs(x = "Adjusted prevalence ratio (log scale)", y = NULL) +
    theme_pub(6.8) +
    theme(
      axis.line.y  = element_blank(),
      axis.ticks.y = element_blank(),
      axis.text.y  = element_blank(),
      axis.line.x  = element_line(color = "#111111", linewidth = 0.32),
      plot.margin  = margin(2, 0, 2, 0, "mm")
    )

  p3a_stats <- ggplot(df_f, aes(y = row_y)) +
    geom_rect(data = zebra_df, aes(xmin = 0, xmax = 1.02, ymin = row_y - 0.48, ymax = row_y + 0.48),
              fill = "#F4F6F9", inherit.aes = FALSE) +
    geom_hline(yintercept = c(0.45, n_rows + 0.55), color = "#111111", linewidth = 0.40) +
    geom_hline(yintercept = 3.50, color = "#94A3B8", linewidth = 0.28, linetype = "dotted") +
    geom_text(aes(x = 0.36, label = cluster_aPR), hjust = 1, family = "Arial", size = forest_text_size) +
    geom_text(aes(x = 0.53, label = apr_fdr_q), hjust = 1, family = "Arial", size = forest_text_size) +
    geom_text(aes(x = 1.00, label = sub_str), hjust = 1, family = "Arial", size = forest_text_size) +
    annotate("text", x = c(0.36, 0.53, 1.00), y = n_rows + 1.13,
             label = c("aPR (95% CI)", "FDR q", "Soc / Spon / Doc (%)"),
             hjust = 1, fontface = "bold", family = "Arial", size = forest_hdr_size) +
    scale_x_continuous(limits = c(0, 1.02), expand = c(0, 0)) +
    forest_y +
    theme_void(base_family = "Arial") +
    theme(plot.margin = margin(2, 2.5, 2, 0, "mm"))

  # Panel 3b: Cross-Sectional Stage Groups (`Pre-Admission` | `In-Training R1-R3`)
  df_s3b <- read_csv(f3b_csv, show_col_types = FALSE) %>%
    filter(theme %in% c("T02", "T04", "T06", "T09", "T11"))
  st_n <- df_s3b %>% distinct(stage, n_stage)
  n_st_tot <- sum(st_n$n_stage)
  get_sn <- function(k) st_n$n_stage[st_n$stage == k][1]
  st_labels <- c(
    "PRE"          = sprintf("Pre-entry\n(n = %s)", comma(get_sn("PRE"))),
    "EARLY_R1"     = sprintf("Year 1\n(n = %s)", comma(get_sn("EARLY_R1"))),
    "MID_R2"       = sprintf("Year 2\n(n = %s)", comma(get_sn("MID_R2"))),
    "LATE_R3_POST" = sprintf("Year 3 or later\n(n = %s)", comma(get_sn("LATE_R3_POST")))
  )
  df_s3b <- df_s3b %>%
    mutate(
      stage_lbl = factor(stage, levels = names(st_labels), labels = unname(st_labels)),
      theme_lbl = factor(theme,
        levels = c("T02", "T06", "T11", "T09", "T04"),
        labels = c("Rotation–thesis dual load", "Shift & call load", "Liminality & distress",
                   "Hierarchy friction", "Scutwork vs teaching")
      )
    )
  traj_cols <- c(
    "Rotation–thesis dual load" = "#B91C1C",
    "Shift & call load"         = "#D97706",
    "Liminality & distress"     = "#7C3AED",
    "Hierarchy friction"        = "#0F4C81",
    "Scutwork vs teaching"      = "#047857"
  )
  pd_st <- position_dodge(width = 0.78)
  p3b <- ggplot(df_s3b, aes(x = stage_lbl, y = pct, color = theme_lbl, shape = theme_lbl)) +
    geom_point(position = pd_st, size = 1.18) +
    geom_errorbar(aes(ymin = wilson95_lo_pct, ymax = wilson95_hi_pct), position = pd_st, width = 0.24, linewidth = 0.45) +
    geom_segment(x = 1.5, xend = 1.5, y = 0, yend = 31.5, inherit.aes = FALSE, linetype = "dashed", color = "#334155", linewidth = 0.42) +
    annotate("text", x = 0.92, y = 33.05, label = "Pre-Admission", family = "Arial", fontface = "bold", size = 2.08, color = "#475569") +
    annotate("text", x = 3.0, y = 33.05, label = "In-Training & Post-Completion", family = "Arial", fontface = "bold", size = 2.08, color = "#111111") +
    scale_color_manual(values = traj_cols) +
    scale_shape_manual(values = c(16, 17, 15, 18, 19)) +
    scale_x_discrete(expand = expansion(add = c(0.70, 0.60))) +
    scale_y_continuous(limits = c(0, 35.0), breaks = c(0, 8, 16, 24, 32)) +
    labs(tag = "b", x = sprintf("Stage-explicit narratives (n = %s; 95%% Wilson CI)", comma(n_st_tot)),
         y = "Narrative salience (%)", color = NULL, shape = NULL) +
    guides(color = guide_legend(ncol = 2), shape = guide_legend(ncol = 2)) +
    theme_pub(6.8) +
    theme(legend.position = "top", legend.margin = margin(0, 0, 0.8, 0, "mm"),
          legend.key.height = unit(2.3, "mm"), plot.margin = margin(3.5, 4.5, 3.5, left_margin_3, "mm"))

  # Panel 3c: Coping Orientation Shares Across Dual-Concordant Pathways
  df_cp <- read_csv(f3c_csv, show_col_types = FALSE)
  tr_order <- c("ZHUANSHUO", "PHD_GUIPEI", "SHEPEI", "WEIPEI", "PRE_MED", "SUPERVISOR_INST", "PUBLIC_OTHER")
  ord_lbls <- df_cp %>%
    distinct(track, label) %>%
    mutate(oi = match(track, tr_order)) %>%
    arrange(desc(oi)) %>%
    pull(label)
  df_cp <- df_cp %>%
    mutate(
      track_lbl = factor(label, levels = ord_lbls),
      coping_lbl = factor(coping,
        levels = c("EXIT_ACTION", "VOICE_CRITIQUE", "ENDURE_PASSIVE", "DEFENSIVE_COPE", "INTEGRATE_SHARE", "NEUTRAL_POLICY"),
        labels = c("Withdrawal", "Structural critique", "Passive endurance", "Defensive coping", "Peer sharing", "Neutral inquiry")
      )
    )

  p3c <- ggplot(df_cp, aes(x = pct, y = track_lbl, fill = coping_lbl)) +
    geom_col(width = 0.68, position = position_stack(reverse = TRUE)) +
    scale_fill_manual(values = c(
      "Withdrawal"          = "#1E1B4B",
      "Structural critique" = "#DC2626",
      "Passive endurance"   = "#D97706",
      "Defensive coping"    = "#64748B",
      "Peer sharing"        = "#0F766E",
      "Neutral inquiry"     = "#CBD5E1"
    )) +
    scale_x_continuous(limits = c(-0.8, 100.5), expand = c(0, 0), breaks = c(0, 25, 50, 75, 100)) +
    labs(tag = "c", x = "Coping orientation share (%)", y = NULL, fill = NULL) +
    guides(fill = guide_legend(nrow = 2, byrow = TRUE)) +
    theme_pub(6.8) +
    theme(legend.position = "top", legend.margin = margin(0, 0, 0.8, 0, "mm"))

  row1_f3 <- (p3a_tbl | p3a_for | p3a_stats) + plot_layout(widths = c(0.44, 0.20, 0.36))
  row2_f3 <- (p3b | p3c) + plot_layout(widths = c(1.00, 1.10))
  fig3 <- row1_f3 / row2_f3 + plot_layout(heights = c(1.22, 1.0))

  ggsave(file.path(fig_dir, "Figure3_BMC_Pathway_Stressors_Coping.pdf"), fig3, width = 183, height = 165, units = "mm", device = cairo_pdf)
  ggsave(file.path(fig_dir, "Figure3_BMC_Pathway_Stressors_Coping.svg"), fig3, width = 183, height = 165, units = "mm", device = svglite)
}

# ==============================================================================
# SUPPLEMENTARY FIGURE S1: Semantic Manifold UMAP & Cluster Alignment (Zero T-Codes)
# ==============================================================================
if (file.exists(umap_csv) && file.exists(cos_csv)) {
  set.seed(20261207)
  dom_pal <- c(
    "Remuneration & dual track" = "#0F4C81",
    "Clinical work & shifts"    = "#D97706",
    "Liminality & distress"     = "#B91C1C",
    "Admission, hiring & exit"  = "#047857",
    "Other or cross-cutting"    = "#94A3B8"
  )
  df_u <- read_csv(umap_csv, show_col_types = FALSE) %>%
    mutate(dom_lbl = recode(domain,
      "D1_Institution_Pay_DualTrack"    = "Remuneration & dual track",
      "D2_Labor_NightShift_Ecology"     = "Clinical work & shifts",
      "D3_Identity_Distress_LifeCourse" = "Liminality & distress",
      "D4_Career_Selection_Exit"        = "Admission, hiring & exit",
      .default                          = "Other or cross-cutting"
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
    mutate(
      lbl = recode(primary_theme,
        "T01" = "Pay", "T02" = "Rotation–thesis", "T04" = "Scutwork",
        "T06" = "Shifts", "T09" = "Hierarchy", "T11" = "Liminality",
        "T13" = "Hiring", "T14" = "Admission"
      ),
      marker_x = cx + recode(primary_theme, T04 = -0.36, T06 = 0.36, T13 = 0.51, .default = 0),
      marker_y = cy + recode(primary_theme, T04 = -0.10, T06 = 0.10, T13 = 0.12, T14 = 0.43, .default = 0)
    )
  offset_centroids <- centroids %>% filter(marker_x != cx | marker_y != cy)

  isl_callouts <- tibble()
  if (file.exists(isl_csv)) {
    df_isl <- read_csv(isl_csv, col_select = c(n_units, center_dim1, center_dim2), show_col_types = FALSE)
    if (nrow(df_isl) > 0) {
      isl_desc <- c("Exam thread", "Stipend thread", "Reform thread")
      isl_callouts <- df_isl %>% slice_head(n = 3) %>%
        mutate(rn = row_number(), isl_lbl = sprintf("%s (n = %s)", isl_desc[rn], comma(n_units)),
               text_x = c(-6.5, -4.8, 12)[rn], text_y = c(12, -1, -15.5)[rn], anchor = c(1, 1, 0)[rn])
    }
  }
  y_rng <- quantile(df_u$dim2, probs = c(0.003, 0.997), na.rm = TRUE)
  centroid_labels <- tibble(
    primary_theme = c("T01", "T02", "T04", "T06", "T09", "T11", "T13", "T14"),
    text_x = c(22, 22, -4.8, -4.8, -4.8, 22, 22, 22),
    text_y = c(-9.5, 15, 5, 17, -6.5, -3.5, 4.3, 9),
    anchor = c(0, 0, 1, 1, 1, 0, 0, 0)
  )
  callouts <- bind_rows(
    centroids %>% inner_join(centroid_labels, by = "primary_theme") %>% select(cx, cy, lbl, text_x, text_y, anchor),
    if (nrow(isl_callouts) > 0) isl_callouts %>% transmute(cx = center_dim1, cy = center_dim2, lbl = isl_lbl, text_x, text_y, anchor)
  ) %>% mutate(leader_x = text_x + if_else(anchor == 1, 0.52, -0.52))

  ps1a <- ggplot(df_sample, aes(x = dim1, y = dim2)) +
    geom_point(aes(color = dom_lbl), size = 0.28, alpha = 0.44, stroke = 0) +
    stat_density_2d(data = df_u, color = "#1E293B", linewidth = 0.18, alpha = 0.42, bins = 7) +
    geom_point(data = centroids, aes(x = marker_x, y = marker_y, fill = dom_lbl), shape = 21, size = 1.65, color = "#FFFFFF", stroke = 0.45, show.legend = FALSE) +
    { if (nrow(isl_callouts) > 0) geom_point(data = isl_callouts, aes(x = center_dim1, y = center_dim2), shape = 22, size = 2.15, fill = "#FEF3C7", color = "#92400E", stroke = 0.48) } +
    geom_segment(data = callouts, aes(x = cx, y = cy, xend = leader_x, yend = text_y), color = "#475569", linewidth = 0.25) +
    geom_point(data = offset_centroids, aes(x = cx, y = cy), size = 0.33, color = "#475569", stroke = 0) +
    geom_label(data = callouts, aes(x = text_x, y = text_y, label = lbl, hjust = anchor),
               family = "Arial", fontface = "bold", size = 1.98, color = "#111111",
               fill = "#FFFFFF", linewidth = 0, label.r = unit(0, "pt"), label.padding = unit(0.45, "mm")) +
    scale_fill_manual(values = dom_pal, guide = "none") +
    coord_cartesian(xlim = c(-25.0, 34.0), ylim = c(y_rng[1] - 2.4, y_rng[2] + 3.2)) +
    scale_color_manual(values = dom_pal) +
    guides(color = guide_legend(nrow = 3, override.aes = list(size = 2.1, alpha = 0.95))) +
    labs(tag = "a", x = sprintf("UMAP 1 (n = %s included narratives)", comma(n_u_tot)), y = "UMAP 2", color = NULL) +
    theme_pub(6.8) +
    theme(legend.position = "top", legend.margin = margin(0, 0, 0.8, 0, "mm"))

  df_cos <- read_csv(cos_csv, show_col_types = FALSE)
  cl_levels_diag <- paste0("C", sprintf("%02d", 1:18))
  df_hm <- df_cos %>%
    pivot_longer(-unsupervised_cluster, names_to = "theme", values_to = "cosine") %>%
    mutate(
      unsupervised_cluster = factor(unsupervised_cluster, levels = rev(cl_levels_diag)),
      theme = factor(theme, levels = paste0("T", sprintf("%02d", 1:18))),
      mark = ifelse(cosine >= 0.50, "*", "")
    )
  ps1b <- ggplot(df_hm, aes(x = theme, y = unsupervised_cluster, fill = cosine)) +
    geom_tile(color = "#FFFFFF", linewidth = 0.18) +
    geom_point(data = df_hm %>% filter(mark == "*"), shape = 8, size = 1.15, stroke = 0.36, color = "#111111") +
    scale_fill_gradient2(
      low = "#1D4ED8", mid = "#FFFFFF", high = "#B91C1C",
      midpoint = 0, limits = c(-0.60, 1.00), oob = scales::squish,
      breaks = c(-0.6, -0.2, 0.2, 0.6, 1.0), labels = c("-0.6", "-0.2", "0.2", "0.6", "1.0"),
      guide = guide_colorbar(display = "rectangles", title.position = "top", title.hjust = 0.5, barwidth = unit(38, "mm"), barheight = unit(2.1, "mm"))
    ) +
    scale_x_discrete(labels = function(theme) sub("^T", "", theme)) +
    scale_y_discrete(labels = function(cl) sub("^C", "", cl)) +
    labs(tag = "b", x = "Deductive residency themes (01–18)", y = "Aligned unsupervised clusters (01–18)", fill = "Centroid cosine similarity (50 PCs)") +
    theme_pub(6.8) +
    theme(axis.text.x = element_text(size = 6.0), axis.text.y = element_text(size = 6.0),
          legend.position = "top", legend.margin = margin(0, 0, 0.8, 0, "mm"))

  fig_s1 <- (ps1a | ps1b) + plot_layout(widths = c(1.08, 1.0))
  ggsave(file.path(fig_dir, "FigureS1_BMC_Semantic_Manifold.pdf"), fig_s1, width = 183, height = 108, units = "mm", device = cairo_pdf)
  ggsave(file.path(fig_dir, "FigureS1_BMC_Semantic_Manifold.svg"), fig_s1, width = 183, height = 108, units = "mm", device = svglite)
}

cat("[step5_generate_bmc_r_figures.R] Completed BMC Medical Education Figures 2, 3, and S1!\n")
