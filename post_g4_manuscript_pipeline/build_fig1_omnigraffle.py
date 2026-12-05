#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Builds Figure 1 (Study Design, PRISMA Screening Funnel & Multi-Lineage Adjudication Architecture)
natively via Mac OmniGraffle 7.18.1 (`omnigraffle-control`, `OMNIGRAFFLE_ACTIVATE=never`) + HealthIcons SVGs,
then opens in Adobe Illustrator 2026 to apply bold box-title hierarchy (`Arial-BoldMT`), save native `.ai`,
and export vector `.pdf` + 300 DPI `.png`.

Peer-Review Convergence Upgrades:
  1. De-jargoned all internal code/version labels (`Fixed Primary Corpus`, readable resident track names, `Same-author backfill`).
  2. Separated `Unresolved / context-insufficient (n = 1,084)` from `Excluded` under `Non-included units` (`M7`).
  3. Removed floating grey vertical stubs between model rows in Panel b; routed a clean central spine (`x = 567`) with perpendicular taps.
  4. Separated `Core 14,278 Consensus` and `Out-of-Platform Check (N = 3,795)` into two distinct boxes in Panel b.
  5. Dynamically formats the human reference benchmark box from `pure_human_irr_and_benchmark_summary.json` (zero author initials).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

OG_BIN = "omnigraffle-control"
AI_BIN = "cli-anything-illustrator"
ICON_ROOT = Path("./assets/healthicons")


def rgb(hex_str: str) -> dict:
    h = hex_str.lstrip("#")
    return {
        "r": round(int(h[0:2], 16) / 255.0, 4),
        "g": round(int(h[2:4], 16) / 255.0, 4),
        "b": round(int(h[4:6], 16) / 255.0, 4),
    }


WHITE = rgb("#FFFFFF")
SLATE_SUBTLE_BG = rgb("#F8FAFC")
INK = rgb("#111111")
INK_MUTED = rgb("#334155")
BORDER_PRIMARY = rgb("#1E293B")
BORDER_SECONDARY = rgb("#475569")
BORDER_DASH = rgb("#64748B")
NAVY_ICON = rgb("#1B365D")

MAGNETS_4 = [
    {"x": 0, "y": -0.5},  # 1: Top
    {"x": 0, "y": 0.5},   # 2: Bottom
    {"x": -0.5, "y": 0},  # 3: Left
    {"x": 0.5, "y": 0},   # 4: Right
]


def box_style(
    font_size: float = 10.8,
    align: str = "left",
    bold: bool = False,
    fill: dict | None = WHITE,
    stroke: dict | None = BORDER_PRIMARY,
    thickness: float = 1.10,
    dashed: bool = False,
    text_col: dict = INK,
) -> dict:
    st = {
        "fill_color": fill,
        "stroke_color": stroke,
        "text_color": text_col,
        "font_name": "Arial-BoldMT" if bold else "ArialMT",
        "text_size": font_size,
        "text_alignment": align,
        "corner_radius": 0,
        "shadow": False,
        "dashed": dashed,
    }
    if stroke is not None:
        st["stroke_thickness"] = thickness
    return st


def build_workflow_model(stats: dict, irr_meta: dict) -> dict:
    n_total = stats.get("n_corpus_total", 66727)
    n_inc = stats.get("n_included_INC", 44093)
    n_noninc = n_total - n_inc
    gate_tot = stats.get("prisma_gate_by_modality", {}).get("TOTAL", {})
    n_irrel = gate_tot.get("EX_IRRELEVANT", 18913)
    n_ad = gate_tot.get("EX_AD_PROMO", 1599)
    n_teach = gate_tot.get("EX_PURE_TEACH", 1038)
    n_unc = gate_tot.get("UNCERTAIN", 1084)

    plat = stats.get("platform_breakdown_INC", {})
    n_bili = plat.get("B站", 40307)
    n_zhihu = plat.get("知乎", 2475)
    n_douyin = plat.get("抖音", 1311)
    p_bili = n_bili * 100.0 / max(1, n_inc)
    p_zhihu = n_zhihu * 100.0 / max(1, n_inc)
    p_douyin = n_douyin * 100.0 / max(1, n_inc)

    tr = stats.get("track_breakdown_INC", {})
    n_zs = tr.get("ZHUANSHUO", 2883)
    n_sp = tr.get("SHEPEI", 889)
    n_wp = tr.get("WEIPEI", 353)
    n_phd = tr.get("PHD_GUIPEI", 307)
    n_pre = tr.get("PRE_MED", 2908)
    n_sup = tr.get("SUPERVISOR_INST", 354)
    n_pub = tr.get("PUBLIC_OTHER", 1338)
    n_unsp = tr.get("UNSPECIFIED", 35061)
    p_unsp = n_unsp * 100.0 / max(1, n_inc)

    pct_inc = n_inc * 100.0 / max(1, n_total)
    pct_noninc = n_noninc * 100.0 / max(1, n_total)

    if irr_meta.get("mode") == "dual_clinician_adjudicated":
        irr_t = (irr_meta.get("dual_clinician_blind_irr_test320") or {}).get("pairwise_head_to_head_metrics") or {}
        gold_line2 = (
            f"Two blind resident coders (κ = {irr_t.get('Q1_cohen_kappa', 0.90):.2f}) → physician adjudication"
        )
    else:
        gold_line2 = "Blind physician coding (15/15 quality probes; 0% track guessing)"

    groups = [
        {
            "id": "grp_panel_a_sources",
            "x": 12, "y": 34, "width": 348, "height": 104,
            "style": box_style(fill=None, stroke=BORDER_DASH, thickness=0.90, dashed=True),
        },
        {
            "id": "grp_panel_b_frontier",
            "x": 384, "y": 34, "width": 366, "height": 292,
            "style": box_style(fill=None, stroke=BORDER_DASH, thickness=0.90, dashed=True),
        },
        {
            "id": "grp_panel_c_triang",
            "x": 384, "y": 356, "width": 366, "height": 164,
            "style": box_style(fill=None, stroke=BORDER_DASH, thickness=0.90, dashed=True),
        },
    ]

    nodes = [
        {
            "id": "lbl_a",
            "text": "a   Multi-platform corpus & eligibility screening",
            "x": 12, "y": 9, "width": 354, "height": 20,
            "style": box_style(font_size=12.6, align="left", bold=True, fill=None, stroke=None),
        },
        {
            "id": "lbl_b",
            "text": "b   Multi-lineage LLM validation & arbitration",
            "x": 384, "y": 9, "width": 370, "height": 20,
            "style": box_style(font_size=12.6, align="left", bold=True, fill=None, stroke=None),
        },
        {
            "id": "lbl_c",
            "text": "c   Convergent mixed methods triangulation",
            "x": 384, "y": 332, "width": 370, "height": 20,
            "style": box_style(font_size=12.6, align="left", bold=True, fill=None, stroke=None),
        },

        # --- PANEL A (x = 12 .. 360, width = 348) ---
        {
            "id": "a_hdr_src",
            "text": f"Fixed Primary Corpus (N = {n_total:,} de-identified units; 2023–2026)",
            "x": 20, "y": 38, "width": 332, "height": 16,
            "style": box_style(font_size=10.4, align="center", bold=True, fill=None, stroke=None, text_col=INK_MUTED),
        },
        {
            "id": "a_src_zhihu",
            "text": "\n\nZhihu Essays\nLong-form Q&A\nn = 825",
            "x": 20, "y": 56, "width": 104, "height": 74,
            "style": box_style(font_size=10.5, align="center"),
            "magnets": MAGNETS_4,
        },
        {
            "id": "a_src_video",
            "text": "\n\nBilibili & Douyin\nASR + OCR Vlogs\nn = 581",
            "x": 134, "y": 56, "width": 104, "height": 74,
            "style": box_style(font_size=10.3, align="center"),
            "magnets": MAGNETS_4,
        },
        {
            "id": "a_src_cmts",
            "text": "\n\nThread Replies\nn = 65,321\nFirst-person 2,872",
            "x": 248, "y": 56, "width": 104, "height": 74,
            "style": box_style(font_size=10.3, align="center"),
            "magnets": MAGNETS_4,
        },
        {
            "id": "a_ethics",
            "text": (
                "Three-Tier Crisis & Privacy Governance (N = 66,727)\n"
                "S0 Paraphrase-eligible (61,552) · S1 Media de-id (5,138)\n"
                "S2 Acute crisis (37 units / 41 audit entries): Aggregate-only"
            ),
            "x": 16, "y": 154, "width": 340, "height": 52,
            "style": box_style(font_size=10.0, align="center", fill=SLATE_SUBTLE_BG, stroke=BORDER_SECONDARY, thickness=1.05),
            "magnets": MAGNETS_4,
        },
        {
            "id": "a_gate_screen",
            "text": (
                f"Operational Codebook Eligibility Gate (Q1 Screening)\n"
                f"N = {n_total:,} screened with parent-thread context\n"
                f"(1,406 posts [2,041 segments] + 65,321 comments)"
            ),
            "x": 16, "y": 222, "width": 340, "height": 52,
            "style": box_style(font_size=10.3, align="center", fill=SLATE_SUBTLE_BG, thickness=1.20),
            "magnets": MAGNETS_4,
        },
        {
            "id": "a_excluded",
            "text": (
                f"Non-included units (n = {n_noninc:,}; {pct_noninc:.1f}%)\n"
                f"Excluded off-topic / non-physician: n = {n_irrel:,}\n"
                f"Excluded commercial / recruitment ads: n = {n_ad:,}\n"
                f"Excluded didactic tutorials: n = {n_teach:,}\n"
                f"Unresolved / insufficient context: n = {n_unc:,}"
            ),
            "x": 88, "y": 290, "width": 272, "height": 84,
            "style": box_style(font_size=10.1, align="center", stroke=BORDER_SECONDARY, thickness=1.05),
            "magnets": MAGNETS_4,
        },
        {
            "id": "a_included",
            "text": (
                f"Model-Classified Substantive Corpus (n = {n_inc:,}; {pct_inc:.1f}%)\n"
                f"Bilibili {n_bili:,} ({p_bili:.1f}%) · Zhihu {n_zhihu:,} ({p_zhihu:.1f}%) · Douyin {n_douyin:,} ({p_douyin:.1f}%)\n"
                f"Residents (4,432): Master's {n_zs:,} · Social {n_sp:,} · Sponsored {n_wp:,} · Doctoral {n_phd:,}\n"
                f"Adjacent (4,600): Pre-med {n_pre:,} · Faculty {n_sup:,} · Public {n_pub:,}\n"
                f"Unspecified track narratives: {n_unsp:,} ({p_unsp:.1f}%)"
            ),
            "x": 12, "y": 392, "width": 348, "height": 96,
            "style": box_style(font_size=9.7, align="center", thickness=1.30),
            "magnets": MAGNETS_4,
        },

        # --- PANEL B (x = 384 .. 750, width = 366; central spine at x = 567) ---
        # Strict 2-column symmetric grid: Col 1 x=394..559 (center 476.5), Col 2 x=575..740 (center 657.5)
        {
            "id": "b_gold",
            "text": (
                "Human Reference Benchmark (n = 480; Locked Test n = 320)\n"
                f"{gold_line2}\n"
                "Crisis audit (37 unique units: 0% refusal · 37.8%–86.5% retained)"
            ),
            "x": 394, "y": 38, "width": 346, "height": 52,
            "style": box_style(font_size=10.1, align="center", fill=SLATE_SUBTLE_BG, thickness=1.20),
            "magnets": MAGNETS_4,
        },
        {
            "id": "b_fam1",
            "text": (
                "Qwen3.8 & Qwen4\n"
                "27B Dense + 35B-A3B (Q8)\n"
                "Primary, IPW & MoE anchor"
            ),
            "x": 394, "y": 112, "width": 165, "height": 50,
            "style": box_style(font_size=10.1, align="center"),
            "magnets": MAGNETS_4,
        },
        {
            "id": "b_fam2",
            "text": (
                "Google Gemma-4-31B\n"
                "Dynamic 6-bit (UD-Q6_K_XL)\n"
                "Full-corpus cross-lineage coder"
            ),
            "x": 575, "y": 112, "width": 165, "height": 50,
            "style": box_style(font_size=10.1, align="center"),
            "magnets": MAGNETS_4,
        },
        {
            "id": "b_fam3",
            "text": (
                "Zhipu GLM-5.3-Flash\n"
                "321B MoE (3.0-bit)\n"
                "Discordant tie-breaker"
            ),
            "x": 394, "y": 188, "width": 165, "height": 50,
            "style": box_style(font_size=10.1, align="center"),
            "magnets": MAGNETS_4,
        },
        {
            "id": "b_fam4",
            "text": (
                "DeepSeek-V4 & Llama-3.3\n"
                "2-bit MoE + 70B-IT (Q8)\n"
                "Discordant tie-breakers"
            ),
            "x": 575, "y": 188, "width": 165, "height": 50,
            "style": box_style(font_size=10.1, align="center"),
            "magnets": MAGNETS_4,
        },
        {
            "id": "b_reconcile",
            "text": (
                "Core 14,278 Consensus\n"
                "Gate AC1 = 0.876\n"
                "5-family vote (n = 2,498)"
            ),
            "x": 394, "y": 264, "width": 165, "height": 54,
            "style": box_style(font_size=10.1, align="center", fill=SLATE_SUBTLE_BG, thickness=1.20),
            "magnets": MAGNETS_4,
        },
        {
            "id": "b_external",
            "text": (
                "Out-of-Platform Check\n"
                "N = 3,795 separate units\n"
                "Xiaohongshu · Kuaishou · Tieba"
            ),
            "x": 575, "y": 264, "width": 165, "height": 54,
            "style": box_style(font_size=9.7, align="center", fill=WHITE, stroke=BORDER_SECONDARY, thickness=1.05, dashed=True),
            "magnets": MAGNETS_4,
        },

        # --- PANEL C (x = 384 .. 750, width = 366) ---
        {
            "id": "c_deductive",
            "text": (
                "1. Deductive Codes\n"
                "Themes T01–T18\n"
                "8 Tracks (Q2)\n"
                "6 Stages (Q3)\n"
                "Coping/Affect (Q4–5)"
            ),
            "x": 394, "y": 364, "width": 111, "height": 74,
            "style": box_style(font_size=10.1, align="center"),
            "magnets": MAGNETS_4,
        },
        {
            "id": "c_epi",
            "text": (
                "2. Multilevel & Bias\n"
                "Thread-cluster GLM\n"
                "Stratified MH OR\n"
                "Same-author backfill\n"
                "2-phase IPW & QBA"
            ),
            "x": 511.5, "y": 364, "width": 111, "height": 74,
            "style": box_style(font_size=9.9, align="center"),
            "magnets": MAGNETS_4,
        },
        {
            "id": "c_umap",
            "text": (
                "3. Manifold Validity\n"
                "Centered 4,096-d\n"
                "Thread-block perm\n"
                "Hungarian K = 18\n"
                "UMAP density map"
            ),
            "x": 629, "y": 364, "width": 111, "height": 74,
            "style": box_style(font_size=10.1, align="center"),
            "magnets": MAGNETS_4,
        },
        {
            "id": "c_joint",
            "text": (
                "Convergent Mixed Methods Joint Display (Table 4 & Figs 2–4)\n"
                "Cluster-adjusted ORs integrated with manifold & S0 narratives"
            ),
            "x": 394, "y": 464, "width": 346, "height": 48,
            "style": box_style(font_size=10.3, align="center", fill=SLATE_SUBTLE_BG, thickness=1.20),
            "magnets": MAGNETS_4,
        },
    ]

    edges = []

    free_lines = [
        # Panel a collector bus -> a_ethics -> a_gate_screen
        {
            "id": "fl_a_bus_u",
            "points": [{"x": 72, "y": 130}, {"x": 72, "y": 143}, {"x": 300, "y": 143}, {"x": 300, "y": 130}],
            "line_type": "orthogonal",
            "head_type": "",
            "stroke_color": BORDER_PRIMARY,
            "stroke_thickness": 1.15,
        },
        {
            "id": "fl_a_bus_drop",
            "points": [{"x": 186, "y": 130}, {"x": 186, "y": 154}],
            "line_type": "straight",
            "head_type": "FilledArrow",
            "stroke_color": BORDER_PRIMARY,
            "stroke_thickness": 1.15,
        },
        {
            "id": "fl_a_eth_to_gate",
            "points": [{"x": 186, "y": 206}, {"x": 186, "y": 222}],
            "line_type": "straight",
            "head_type": "FilledArrow",
            "stroke_color": BORDER_PRIMARY,
            "stroke_thickness": 1.15,
        },
        # PRISMA main vertical spine (x=46, y=274 -> y=392)
        {
            "id": "fl_prisma_spine",
            "points": [{"x": 46, "y": 274}, {"x": 46, "y": 392}],
            "line_type": "straight",
            "head_type": "FilledArrow",
            "stroke_color": BORDER_PRIMARY,
            "stroke_thickness": 1.30,
        },
        # PRISMA horizontal non-included branch (x=46, y=332 -> x=88, y=332)
        {
            "id": "fl_prisma_excl",
            "points": [{"x": 46, "y": 332}, {"x": 88, "y": 332}],
            "line_type": "straight",
            "head_type": "FilledArrow",
            "stroke_color": BORDER_SECONDARY,
            "stroke_thickness": 1.10,
        },
        # Panel b strictly collinear 2-column routing (476.5 / 567.0 / 657.5)
        # EVERY arrowhead sits on a pure 2-point `straight` vertical/horizontal segment (zero tilted arrowheads!)
        {
            "id": "fl_b_top_stem",
            "points": [{"x": 567, "y": 90}, {"x": 567, "y": 99}],
            "line_type": "straight",
            "head_type": "",
            "stroke_color": BORDER_PRIMARY,
            "stroke_thickness": 1.10,
        },
        {
            "id": "fl_b_r1_bar",
            "points": [{"x": 476.5, "y": 99}, {"x": 657.5, "y": 99}],
            "line_type": "straight",
            "head_type": "",
            "stroke_color": BORDER_PRIMARY,
            "stroke_thickness": 1.10,
        },
        {
            "id": "fl_b_r1_left",
            "points": [{"x": 476.5, "y": 99}, {"x": 476.5, "y": 112}],
            "line_type": "straight",
            "head_type": "FilledArrow",
            "stroke_color": BORDER_PRIMARY,
            "stroke_thickness": 1.10,
        },
        {
            "id": "fl_b_r1_right",
            "points": [{"x": 657.5, "y": 99}, {"x": 657.5, "y": 112}],
            "line_type": "straight",
            "head_type": "FilledArrow",
            "stroke_color": BORDER_PRIMARY,
            "stroke_thickness": 1.10,
        },
        {
            "id": "fl_b_r1_left_arr",
            "points": [{"x": 476.5, "y": 162}, {"x": 476.5, "y": 188}],
            "line_type": "straight",
            "head_type": "FilledArrow",
            "stroke_color": BORDER_PRIMARY,
            "stroke_thickness": 1.10,
        },
        {
            "id": "fl_b_r1_right_arr",
            "points": [{"x": 657.5, "y": 162}, {"x": 657.5, "y": 188}],
            "line_type": "straight",
            "head_type": "FilledArrow",
            "stroke_color": BORDER_PRIMARY,
            "stroke_thickness": 1.10,
        },
        {
            "id": "fl_b_r12_bridge",
            "points": [{"x": 476.5, "y": 173}, {"x": 657.5, "y": 173}],
            "line_type": "straight",
            "head_type": "",
            "stroke_color": BORDER_PRIMARY,
            "stroke_thickness": 1.10,
        },
        {
            "id": "fl_b_to_cons",
            "points": [{"x": 476.5, "y": 238}, {"x": 476.5, "y": 264}],
            "line_type": "straight",
            "head_type": "FilledArrow",
            "stroke_color": BORDER_PRIMARY,
            "stroke_thickness": 1.15,
        },
        {
            "id": "fl_b_r2_right_drop",
            "points": [{"x": 657.5, "y": 238}, {"x": 657.5, "y": 249}],
            "line_type": "straight",
            "head_type": "",
            "stroke_color": BORDER_PRIMARY,
            "stroke_thickness": 1.10,
        },
        {
            "id": "fl_b_r23_bridge",
            "points": [{"x": 476.5, "y": 249}, {"x": 657.5, "y": 249}],
            "line_type": "straight",
            "head_type": "",
            "stroke_color": BORDER_PRIMARY,
            "stroke_thickness": 1.10,
        },
        {
            "id": "fl_b_tap_ext",
            "points": [{"x": 657.5, "y": 249}, {"x": 657.5, "y": 264}],
            "line_type": "straight",
            "head_type": "FilledArrow",
            "stroke_color": BORDER_SECONDARY,
            "stroke_thickness": 1.05,
            "dashed": True,
        },
        # Panel c bottom collector bus
        {
            "id": "fl_c_bus_u",
            "points": [{"x": 449.5, "y": 438}, {"x": 449.5, "y": 450}, {"x": 684.5, "y": 450}, {"x": 684.5, "y": 438}],
            "line_type": "orthogonal",
            "head_type": "",
            "stroke_color": BORDER_PRIMARY,
            "stroke_thickness": 1.15,
        },
        {
            "id": "fl_c_bus_drop",
            "points": [{"x": 567, "y": 438}, {"x": 567, "y": 464}],
            "line_type": "straight",
            "head_type": "FilledArrow",
            "stroke_color": BORDER_PRIMARY,
            "stroke_thickness": 1.15,
        },
        # Co-linear horizontal handoff: a_included right (360, 418) -> c_deductive lower-left (394, 418)
        {
            "id": "fl_a_to_c",
            "points": [{"x": 360, "y": 418}, {"x": 394, "y": 418}],
            "line_type": "straight",
            "head_type": "FilledArrow",
            "stroke_color": BORDER_PRIMARY,
            "stroke_thickness": 1.15,
            "dashed": True,
        },
        # Orthogonal inter-panel gutter handoff (x=372, clear of lbl_c at x=384): b_reconcile left (394, 291) -> c_deductive upper-left (394, 382)
        {
            "id": "fl_b_to_c_stem",
            "points": [{"x": 394, "y": 291}, {"x": 372, "y": 291}, {"x": 372, "y": 382}],
            "line_type": "orthogonal",
            "head_type": "",
            "stroke_color": BORDER_PRIMARY,
            "stroke_thickness": 1.10,
            "dashed": True,
        },
        {
            "id": "fl_b_to_c_arr",
            "points": [{"x": 372, "y": 382}, {"x": 394, "y": 382}],
            "line_type": "straight",
            "head_type": "FilledArrow",
            "stroke_color": BORDER_PRIMARY,
            "stroke_thickness": 1.10,
            "dashed": True,
        },
    ]

    vectors = []
    icon_specs = [
        ("vec_book", ICON_ROOT / "objects/register-book.svg", 63, 60, 17, 17),
        ("vec_video", ICON_ROOT / "symbols/video.svg", 177, 60, 17, 17),
        ("vec_doc", ICON_ROOT / "people/doctor.svg", 291, 60, 17, 17),
    ]
    for vid, svg_p, vx, vy, vw, vh in icon_specs:
        if svg_p.is_file():
            vectors.append({
                "id": vid,
                "asset_path": str(svg_p),
                "x": vx, "y": vy, "width": vw, "height": vh,
                "fill_color": NAVY_ICON,
                "stroke_color": None,
                "stroke_thickness": 0,
            })

    return {
        "version": 1,
        "name": "Figure1_Guipei_Study_Architecture",
        "canvas_size": {"width": 766, "height": 530},
        "groups": groups,
        "nodes": nodes,
        "edges": edges,
        "free_lines": free_lines,
        "images": [],
        "vectors": vectors,
    }


BOLD_BOX_TITLES = [
    "Zhihu Essays",
    "Bilibili & Douyin",
    "Thread Replies",
    "Operational Codebook Eligibility Gate",
    "Non-included units",
    "Model-Classified Substantive Corpus",
    "Three-Tier Crisis & Privacy Governance",
    "Human Reference Benchmark",
    "Qwen3.8 & Qwen4",
    "Google Gemma-4-31B",
    "Zhipu GLM-5.3-Flash",
    "DeepSeek-V4 & Llama-3.3",
    "Core 14,278 Consensus",
    "Out-of-Platform Check",
    "1. Deductive Codes",
    "2. Multilevel & Bias",
    "3. Manifold Validity",
    "Convergent Mixed Methods Joint Display",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stats-json",
        type=Path,
        default=Path("./post_g4_manuscript_pipeline/outputs/manuscript_tables/corpus_statistical_summary.json"),
    )
    ap.add_argument(
        "--irr-json",
        type=Path,
        default=Path("./post_g4_manuscript_pipeline/outputs/manuscript_tables/pure_human_irr_and_benchmark_summary.json"),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("./post_g4_manuscript_pipeline/outputs/figures/fig1_study_architecture"),
    )
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = json.loads(args.stats_json.read_text(encoding="utf-8")) if args.stats_json.is_file() else {}
    irr_meta = json.loads(args.irr_json.read_text(encoding="utf-8")) if args.irr_json.is_file() else {}

    model = build_workflow_model(stats, irr_meta)
    model_path = out_dir / "fig1_workflow_model.json"
    model_path.write_text(json.dumps(model, ensure_ascii=False, indent=2), encoding="utf-8")

    graffle_path = out_dir / "Figure1_Study_Architecture.graffle"
    env = {**os.environ, "OMNIGRAFFLE_ACTIVATE": "never"}

    if graffle_path.exists():
        graffle_path.unlink()
    subprocess.run([OG_BIN, "create", "--output", str(graffle_path), "--launch"], check=True, env=env)
    apply_out = subprocess.check_output(
        [OG_BIN, "apply", "--document", str(graffle_path), "--model", str(model_path), "--mode", "replace_owned"],
        text=True,
        env=env,
    )
    print("[OmniGraffle apply]", apply_out.strip()[:300])
    subprocess.run([OG_BIN, "save", "--document", str(graffle_path)], check=True, env=env)
    subprocess.run(
        [OG_BIN, "export", "--document", str(graffle_path), "--all-dir", str(out_dir), "--stem", "Figure1_OmniGraffle_Raw"],
        check=True,
        env=env,
    )
    subprocess.run([OG_BIN, "close", "--document", str(graffle_path)], check=False, env=env)

    raw_pdf = out_dir / "Figure1_OmniGraffle_Raw.pdf"
    final_ai = out_dir / "Figure1_Study_Architecture.ai"
    final_pdf = out_dir / "Figure1_Study_Architecture.pdf"
    final_png = out_dir / "Figure1_Study_Architecture_300dpi.png"

    if raw_pdf.is_file():
        open_res = json.loads(subprocess.check_output([AI_BIN, "doc", "open", str(raw_pdf)], text=True))
        doc_name = open_res.get("result", {}).get("name") or raw_pdf.name
        subprocess.run([AI_BIN, "doc", "save-as", str(final_ai), "--doc", doc_name, "--overwrite"], check=True)
        ai_doc_name = final_ai.name
        for title_sub in BOLD_BOX_TITLES:
            subprocess.run(
                [AI_BIN, "text", "update", "--doc", ai_doc_name, "--contains", title_sub, "--set-font", "Arial-BoldMT", "--all"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )

        paths_res = json.loads(subprocess.check_output([AI_BIN, "object", "list", "--doc", ai_doc_name, "--type", "path"], text=True))
        box_rects = []
        for idx_r, p in enumerate(paths_res.get("result", {}).get("items", [])):
            b = p.get("bounds") or {}
            pw, ph = float(b.get("w", 0)), float(b.get("h", 0))
            if pw >= 95 and ph >= 38:
                box_rects.append((idx_r, float(b["x"]), float(b["y"]), pw, ph))

        texts_res = json.loads(subprocess.check_output([AI_BIN, "text", "list", "--doc", ai_doc_name], text=True))
        box_items: dict[int, list[tuple[str, float, float, float, float]]] = {}
        for t in texts_res.get("result", {}).get("items", []):
            cont = (t.get("contents") or "").strip()
            if not cont or cont.startswith(("a   ", "b   ", "c   ")):
                continue
            tb = t.get("bounds") or {}
            tx, ty, tw, th = float(tb.get("x", 0)), float(tb.get("y", 0)), float(tb.get("w", 0)), float(tb.get("h", 0))
            tcx, tcy = tx + tw / 2.0, ty + th / 2.0
            cands = [
                (idx_r, rx, ry, rw, rh)
                for (idx_r, rx, ry, rw, rh) in box_rects
                if (rx - 18.0) <= tcx <= (rx + rw + 18.0) and (ry - 6.0) <= tcy <= (ry + rh + 6.0)
            ]
            if not cands:
                continue
            idx_r, rx, ry, rw, rh = min(cands, key=lambda r: r[3] * r[4])
            box_items.setdefault(idx_r, []).append((str(t["uuid"]), tx, ty, tw, th))

        rect_map = {idx_r: (rx, ry, rw, rh) for (idx_r, rx, ry, rw, rh) in box_rects}
        n_recentered = 0
        for idx_r, items_in_box in box_items.items():
            rx, ry, rw, rh = rect_map[idx_r]
            target_cx = rx + rw / 2.0
            items_sorted = sorted(items_in_box, key=lambda it: it[2] + it[4] / 2.0)
            line_groups: list[list[tuple[str, float, float, float, float]]] = []
            for it in items_sorted:
                icy = it[2] + it[4] / 2.0
                if line_groups and abs((line_groups[-1][0][2] + line_groups[-1][0][4] / 2.0) - icy) <= 4.5:
                    line_groups[-1].append(it)
                else:
                    line_groups.append([it])
            for grp in line_groups:
                line_left = min(x[1] for x in grp)
                line_right = max(x[1] + x[3] for x in grp)
                dx = target_cx - (line_left + line_right) / 2.0
                if abs(dx) > 0.20:
                    for u_id, _, _, _, _ in grp:
                        subprocess.run(
                            [AI_BIN, "object", "move", "--doc", ai_doc_name, "--uuid", u_id, "--by", f"{dx:.3f}", "0"],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            check=False,
                        )
                        n_recentered += 1
        print(f"[Illustrator Centering] Re-centered {n_recentered} text frames across baseline-grouped lines.")

        subprocess.run([AI_BIN, "doc", "save-as", str(final_ai), "--doc", ai_doc_name, "--overwrite"], check=True)
        subprocess.run([AI_BIN, "export", "pdf", str(final_pdf), "--doc", ai_doc_name, "--overwrite"], check=True)
        subprocess.run([AI_BIN, "export", "png", str(final_png), "--doc", ai_doc_name, "--dpi", "300", "--overwrite"], check=True)
        subprocess.run([AI_BIN, "doc", "close", "--doc", ai_doc_name, "--discard-changes"], check=False)

    print(f"[Figure 1 Upgraded Done] Outputs in {out_dir}")


if __name__ == "__main__":
    main()
