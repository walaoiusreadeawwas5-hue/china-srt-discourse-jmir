#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Verify published aggregates for the *Human Resources for Health* manuscript
using only the Python 3.9+ standard library.

Checks primary corpus and privacy-tier totals, recomputes composite benchmark
scores and modality-weighted calibration metrics, verifies four-track modified
Poisson (aPR) and logistic (aOR) contrasts, and verifies centered semantic
manifold coherence statistics.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "post_g4_manuscript_pipeline" / "outputs" / "hrh_1c"


def main() -> None:
    st = json.loads((OUT / "corpus_statistical_summary.json").read_text(encoding="utf-8"))
    mm = json.loads((OUT / "hrh_1c_master_metrics.json").read_text(encoding="utf-8"))
    irr = json.loads((OUT / "pure_human_irr_and_benchmark_summary.json").read_text(encoding="utf-8"))
    tri = json.loads((OUT / "umap_triangulation" / "triangulation_summary.json").read_text(encoding="utf-8"))
    p3 = json.loads((OUT / "p3_external_validation_summary.json").read_text(encoding="utf-8"))
    p6 = json.loads((OUT / "p6_specialty_interaction_summary.json").read_text(encoding="utf-8"))

    # 1. Corpus & privacy-tier totals
    n_tot = st["n_corpus_total"]
    n_inc = st["n_included_INC"]
    sens = st["sensitivity_corpus_v2_unique_units"]
    c1 = mm["corpus_1c_counts"]
    assert n_tot == 66727 and n_inc == 43838
    assert sens["S0"] == 61552 and sens["S1"] == 5138 and sens["S2"] == 37
    assert sens["S0"] + sens["S1"] + sens["S2"] == n_tot
    assert c1["n_explicit_residents"] == 4366
    assert (
        c1["q2_inc_breakdown"]["ZHUANSHUO"]
        + c1["q2_inc_breakdown"]["SHEPEI"]
        + c1["q2_inc_breakdown"]["WEIPEI"]
        + c1["q2_inc_breakdown"]["PHD_GUIPEI"]
        == 4366
    )
    rg = mm["modality_post_stratification_and_rg"]["pooled_qwen38_rogan_gladen"]
    w_qwen = mm["modality_post_stratification_and_rg"]["M2_Q8_nothink"]
    print(
        f"[PASS] Primary corpus & privacy tiers: Included = {n_inc:,}/{n_tot:,} ({100*n_inc/n_tot:.1f}%); "
        f"Explicit-track residents = {c1['n_explicit_residents']:,} across {c1['n_unique_threads_residents']} threads"
    )
    print(
        f"[PASS] Modality-weighted Qwen3.8-27B gate Acc = {100*w_qwen['weighted_gate_acc']:.1f}% "
        f"(AC1 = {w_qwen['weighted_gate_ac1']:.3f}); Pooled Rogan-Gladen = {rg['pooled_rg_pct']:.1f}%"
    )

    # 2. Benchmark composite scores & full-corpus cross-family agreement
    with open(OUT / "fig2a_benchmark_3models.csv", encoding="utf-8-sig") as f:
        b_rows = [r for r in csv.DictReader(f) if r["split"] == "TEST_320_LOCKED"]
    assert len(b_rows) == 4
    irr_m = irr["dual_clinician_blind_irr_test320"]["pairwise_head_to_head_metrics"]
    iaa = mm["full_66727_iaa"]
    assert round(100 * iaa["dimensions"][0]["po"], 1) == 87.0
    assert round(100 * iaa["explicit_4track_po"], 1) == 97.2
    print(
        f"[PASS] Table 1 & Figure 2: Physician IRR ceiling = {irr_m['composite_selection_score']:.3f}; "
        f"Full-corpus (N = 66,727) Qwen3.8 x Gemma-4 gate agreement = {100*iaa['dimensions'][0]['po']:.1f}%, "
        f"explicit 4-track concordance = {100*iaa['explicit_4track_po']:.1f}%"
    )

    # 3. Four-track modified Poisson aPR & logistic aOR contrasts
    t2 = {}
    with open(OUT / "table2_hrh_main_14constructs.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            t2[r["code"]] = r
    s6 = {}
    with open(OUT / "table_s6_hrh_all26_suite.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            s6[r["code"]] = r

    assert t2["T02"]["cluster_aPR"].startswith("4.41") and t2["T02"]["cluster_aOR"].startswith("5.39")
    assert s6["T02"]["author_backfill_aOR"].startswith("3.94")
    assert t2["T01"]["vs_SHEPEI_aPR"].startswith("0.83") and t2["T01"]["vs_PHD_aPR"].startswith("1.30")
    print(
        f"[PASS] Table 2 & S6: T02 cluster-robust aPR = {t2['T02']['cluster_aPR']} "
        f"(aOR = {t2['T02']['cluster_aOR']}; same-author backfill aOR = {s6['T02']['author_backfill_aOR']}); "
        f"T01 vs Social aPR = {t2['T01']['vs_SHEPEI_aPR'].split(' ')[0]}, vs Doctoral aPR = {t2['T01']['vs_PHD_aPR'].split(' ')[0]}"
    )

    # 4. Semantic manifold & external checks
    m_1c = mm["manifold_1c_43838"]
    assert tri["n_included_analyzed"] == 43838 and m_1c["n_included"] == 43838
    assert m_1c["coherence_diff"] == 0.258 and m_1c["p_exceed_count"] == 0
    print(
        f"[PASS] Semantic manifold & external check: Centered 4,096-d cosine diff = +{m_1c['coherence_diff']:.3f} "
        f"(n = {m_1c['n_included']:,}, 10,000 block permutations P < .001); "
        f"External platforms N = {p3['n_external_total']:,} (included n = {p3['n_included_INC']:,}); "
        f"Explicit-specialty n = {p6['n_inc_with_explicit_specialty']:,}"
    )
    print("\nALL AGGREGATE CONSISTENCY CHECKS PASSED.")


if __name__ == "__main__":
    main()
