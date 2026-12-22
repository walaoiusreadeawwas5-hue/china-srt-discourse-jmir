#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Verify published aggregates for the *Frontiers in Medicine* manuscript
using only the Python 3.9+ standard library.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BMC = ROOT / "post_g4_manuscript_pipeline" / "outputs" / "bmc_med_educ"
AUX = ROOT / "post_g4_manuscript_pipeline" / "outputs" / "shared_aggregates"


def main() -> None:
    mm = json.loads((BMC / "bmc_master_metrics.json").read_text(encoding="utf-8"))
    st = json.loads((AUX / "corpus_statistical_summary.json").read_text(encoding="utf-8"))
    tri = json.loads((AUX / "umap_triangulation" / "triangulation_summary.json").read_text(encoding="utf-8"))
    p3 = json.loads((AUX / "p3_external_validation_summary.json").read_text(encoding="utf-8"))
    p6 = json.loads((AUX / "p6_specialty_interaction_summary.json").read_text(encoding="utf-8"))

    # 1. Corpus & privacy-tier totals
    n_tot = st["n_corpus_total"]
    n_inc = st["n_included_INC"]
    sens = st["sensitivity_corpus_v2_unique_units"]
    pc = mm["primary_dual_cohort"]
    assert n_tot == 66727 and n_inc == 43838
    assert sens["S0"] == 61552 and sens["S1"] == 5138 and sens["S2"] == 37
    assert pc["n_total"] == 3092 and pc["n_threads"] == 710 and pc["n_authors"] == 2535
    assert sum(pc["tracks"].values()) == 3092
    print(
        f"[PASS] Corpus & dual-concordant pathway cohort: Included = {n_inc:,}/{n_tot:,} ({100*n_inc/n_tot:.1f}%); "
        f"Dual-concordant explicit pathways = {pc['n_total']:,} across {pc['n_threads']} threads"
    )

    # 2. Two-round physician benchmark pathway accuracy & abstention
    pb = mm["pathway_benchmark_test320"]
    iaa = mm["inherited_corpus_and_manifold"]["full_66727_iaa"]
    assert pb["dual_physicians"]["four_track_disc_k_n"] == [37, 37]
    assert pb["dual_std_gemma"]["cross_track_errors"] == 0
    assert round(100 * pb["dual_std_gemma"]["unspec_abstain"][0], 1) == 86.8
    assert round(100 * pb["dual_think_gemma"]["unspec_abstain"][0], 1) == 95.3
    assert round(100 * iaa["explicit_4track_po"], 1) == 97.2
    print(
        f"[PASS] Pathway validation: 0.0% cross-pathway confusion on locked physician benchmark; "
        f"Unstated-pathway abstention = 86.8% (95.3% with bounded reasoning); "
        f"Full-corpus 4-pathway concordance = {100*iaa['explicit_4track_po']:.1f}%"
    )

    # 3. Core 13 outcomes modified Poisson aPR contrasts
    t2 = {}
    with open(BMC / "table2_bmc_core13_apr.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            t2[r["code"]] = r
    assert len(t2) == 13
    assert t2["T02"]["cluster_aPR"].startswith("3.72")
    assert t2["T01"]["vs_SHEPEI_aPR"].startswith("0.80") and t2["T01"]["vs_PHD_aPR"].startswith("1.32")
    assert t2["T13"]["cluster_aPR"].startswith("0.74") and t2["T18"]["cluster_aPR"].startswith("0.32")
    print(
        f"[PASS] Table 2 modified Poisson contrasts: Rotation-thesis aPR = {t2['T02']['cluster_aPR']}; "
        f"Stipend vs Social aPR = {t2['T01']['vs_SHEPEI_aPR'].split()[0]}, vs Doctoral = {t2['T01']['vs_PHD_aPR'].split()[0]}; "
        f"Hiring barriers aPR = {t2['T13']['cluster_aPR']}"
    )

    # 4. Semantic manifold & external checks
    assert tri["n_included_analyzed"] == 43838
    print(
        f"[PASS] Semantic manifold & external checks: n = {tri['n_included_analyzed']:,} included narratives; "
        f"External platforms N = {p3['n_external_total']:,}; Explicit-specialty n = {p6['n_inc_with_explicit_specialty']:,}"
    )
    print("\nALL AGGREGATE CONSISTENCY CHECKS PASSED.")


if __name__ == "__main__":
    main()
