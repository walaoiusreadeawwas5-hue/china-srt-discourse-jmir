#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Check selected published aggregates using the Python 3.9+ standard library.

Checks corpus totals, composite scores recomputed from saved component metrics,
selected saved odds ratios, and the embedding-analysis sample count. Displays
additional stored estimates for reference. Record-level model fitting and
inference require the corresponding controlled-access inputs.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "post_g4_manuscript_pipeline" / "outputs"


def main() -> None:
    st = json.loads((OUT / "manuscript_tables/corpus_statistical_summary.json").read_text(encoding="utf-8"))
    ev = json.loads((OUT / "manuscript_tables/gold_480_eval_reports/gold_480_evaluation_summary.json").read_text(encoding="utf-8"))
    irr = json.loads((OUT / "manuscript_tables/pure_human_irr_and_benchmark_summary.json").read_text(encoding="utf-8"))
    sup = json.loads((OUT / "manuscript_tables/peer_review_supplemental_metrics.json").read_text(encoding="utf-8"))
    tri = json.loads((OUT / "umap_triangulation/triangulation_summary.json").read_text(encoding="utf-8"))
    p3 = json.loads((OUT / "manuscript_tables/p3_external_validation_summary.json").read_text(encoding="utf-8"))
    p6 = json.loads((OUT / "manuscript_tables/p6_specialty_interaction_summary.json").read_text(encoding="utf-8"))

    # Check corpus counts and privacy-tier totals against the published values.
    n_tot = st["n_corpus_total"]
    n_inc = st["n_included_INC"]
    sens = st["sensitivity_corpus_v2_unique_units"]
    assert n_tot == 66727 and n_inc == 44093
    assert sens["S0"] == 61552 and sens["S1"] == 5138 and sens["S2"] == 37
    assert sens["S0"] + sens["S1"] + sens["S2"] == n_tot
    rg = sup["M7_rogan_gladen_gate_prevalence"]
    print(
        f"[PASS] Corpus and privacy-tier totals: Included = {n_inc:,}/{n_tot:,} ({100*n_inc/n_tot:.1f}%)"
    )
    print(
        f"[INFO] Stored Rogan-Gladen estimate = {100*rg['rogan_gladen_adjusted_proportion']:.1f}% "
        f"(95% CI {100*rg['rogan_gladen_95ci'][0]:.1f}%-{100*rg['rogan_gladen_95ci'][1]:.1f}%)"
    )

    # Recompute each composite score from the saved test-set component metrics.
    for mk, mobj in ev["models"].items():
        ms = mobj["splits"]["TEST_320_LOCKED"]
        mean_q26 = (
            ms["Q2_identity_track"]["macro_f1"]
            + ms["Q3_training_stage"]["macro_f1"]
            + ms["Q4_coping_orientation"]["macro_f1"]
            + ms["Q5_affect_5class_v2_1"]["macro_f1"]
            + ms["Q6_comment_stance"]["macro_f1"]
        ) / 5.0
        recomputed = (
            0.30 * ms["Q1_gate_5class"]["macro_f1"]
            + 0.15 * ms["exclusion_rules"]["exclusion_intercept_recall"]
            + 0.30 * ms["themes_multilabel"]["micro_f1"]
            + 0.25 * mean_q26
        )
        assert abs(recomputed - ms["composite_selection_score"]) <= 2e-4, f"Composite mismatch on {mk}"
    irr_m = irr["dual_clinician_blind_irr_test320"]["pairwise_head_to_head_metrics"]
    print(
        f"[PASS] Table 2 & S4b: Verified exact composite score formula across all {len(ev['models'])} LLM checkpoints "
        f"(Human ceiling = {irr_m['composite_selection_score']:.4f}; Qwen3.8 reasoning = "
        f"{ev['models']['M2_Q8_think']['splits']['TEST_320_LOCKED']['composite_selection_score']:.4f})"
    )

    # Check selected saved effect estimates and the reported log-odds reduction.
    n1_rows = {}
    with open(OUT / "manuscript_tables/table3b_n1_multilevel_ipw_qba_suite.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            n1_rows[r["code"]] = r
    dis_rows = {}
    with open(OUT / "manuscript_tables/table3c_disaggregated_reference_tracks.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            dis_rows[r["code"]] = r

    t02_glm = n1_rows["T02"]["M2_ClusterRobust_MV_aOR"]
    t02_bf = n1_rows["T02"]["M3_USR_TrackBackfill_aOR"]
    log_red = 1.0 - math.log(4.18) / math.log(5.73)
    assert t02_glm.startswith("5.73") and t02_bf.startswith("4.18")
    assert round(log_red * 100) == 18
    print(
        f"[PASS] Table 3 & S6: Primary cluster-robust GLM T02 aOR = {t02_glm}; "
        f"Same-author backfill = {t02_bf} ({log_red*100:.1f}% log-odds reduction); "
        f"T11 vs Doctoral aOR = {float(dis_rows['T11']['vs_PHD_GUIPEI_cluster_mv_aOR']):.2f}"
    )

    # Check the embedding-analysis count, then display stored summary metrics.
    m8 = sup["M8_N4_centered_manifold_and_thread_block_permutation"]["mean_centered_4096d"]
    assert tri["n_included_analyzed"] == 44093
    print(f"[PASS] Embedding-analysis sample count = {tri['n_included_analyzed']:,}")
    print(
        f"[INFO] Stored Figure 4 & Table S7 summaries: Centered 4,096-d cosine diff = +{m8['coherence_diff_micro']:.3f} "
        f"(Hungarian mean = {m8['hungarian_aligned_mean_cosine_centered']:.3f}); "
        f"Out-of-platform N = {p3['n_external_total']:,} (included n = {p3['n_included_INC']:,}); "
        f"Explicit-specialty narratives n = {p6['n_inc_with_explicit_specialty']:,}"
    )
    print("\nALL AGGREGATE CONSISTENCY CHECKS PASSED.")


if __name__ == "__main__":
    main()
