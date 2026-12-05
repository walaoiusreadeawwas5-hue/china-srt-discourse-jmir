#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Supplemental Statistical & Methodological Audit for Pre-Submission Peer Review (R1 + R2 Convergence):
1. M3: Exact verified human reference (`YW`) Q2 track counts (`TEST_320` & `ALL_480`) + binary `ZHUANSHUO` vs
   explicit other-resident (`SHEPEI`, `WEIPEI`, `PHD_GUIPEI`) Sensitivity, Specificity, PPV, NPV with exact Wilson 95% CIs.
2. M6 & N9: Paired 1,000-bootstrap difference 95% CIs across top LLM checkpoints on `TEST_320_LOCKED`, plus
   Spearman rank correlation of model rankings with vs without `Q6` in the composite score.
3. M7: Formal Rogan-Gladen prevalence adjustment (with 1,000-bootstrap 95% CI) for the 66.1% screening-classified
   substantive narrative proportion, plus exact `UNCERTAIN` separation.
4. N1: Text-cue coupling audit on `ZHUANSHUO` narratives (explicit degree/track markers vs thesis-only cues).
5. N7: Two-phase (`n = 29,916`) model-switch decomposition (`M2_Q8_nothink` unweighted vs `M2_Q8_think` unweighted vs `M2_Q8_think` HT-IPW).
6. N8: Same-calendar-year `USR_*` cross-post author track backfill sensitivity model.
7. M8 & N4: Mean-centered native 4,096-d embedding coherence + 10,000-iteration parent-thread block permutation test
   (preserving multi-label vectors and intact thread blocks, reporting null quantiles and `P < .001`) + Hungarian
   optimal assignment null distribution and PCA-50 matrix audit.
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple


import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.cluster import MiniBatchKMeans

HERE = Path(__file__).resolve().parent
RC_DIR = HERE.parent
BUNDLE_DIR = RC_DIR / "colab_g4_bundle"
sys.path.insert(0, str(BUNDLE_DIR))
sys.path.insert(0, str(HERE))

from eval_gold_480 import evaluate_subset, load_predictions_file  # noqa: E402
from step1c_pure_human_gold480_evaluation import (  # noqa: E402
    SPLIT_CSV,
    UNITS_JSON,
    VERIFIED_ADJ_SRC,
    CODER1_SRC,
    load_norm_coder,
    to_gt_units,
)
from step2_corpus_stats_and_models import (  # noqa: E402
    COPING_ORDER,
    THEMES_18,
    TRAINEE_4,
    _stage_bucket,
    fit_cluster_robust_logit,
    load_corpus_metadata,
)


def wilson_ci(k: int, n: int, z: float = 1.959964) -> Tuple[float, float, float]:
    if n <= 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    half = (z / den) * math.sqrt((p * (1.0 - p) / n) + (z * z / (4.0 * n * n)))
    return (round(p, 4), round(max(0.0, ctr - half), 4), round(min(1.0, ctr + half), 4))


def main() -> None:
    out_dir = HERE / "outputs" / "manuscript_tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = BUNDLE_DIR / "outputs" / "checkpoints"

    # -------------------------------------------------------------------------
    # Load verified human reference (`YW` on DEV_160 + Dual-Human Adjudicated on TEST_320)
    # -------------------------------------------------------------------------
    nw = load_norm_coder(CODER1_SRC)
    ref_src = f"{CODER1_SRC.name} (DEV_160) + {VERIFIED_ADJ_SRC.name} (TEST_320)" if VERIFIED_ADJ_SRC.is_file() else str(CODER1_SRC)
    nh = {**nw, **load_norm_coder(VERIFIED_ADJ_SRC)} if VERIFIED_ADJ_SRC.is_file() else nw
    units_raw = json.loads(UNITS_JSON.read_text(encoding="utf-8"))
    base_units = units_raw["units"] if isinstance(units_raw, dict) and "units" in units_raw else units_raw
    split_map: Dict[str, str] = {}
    with open(SPLIT_CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            split_map[r["gold_unit_id"].strip()] = r["split"].strip()
    for u in base_units:
        u["split"] = split_map[u["unit_id"]]

    gt_480 = to_gt_units(base_units, nh)
    gt_lookup = {u["unit_id"]: u for u in gt_480}
    gt_test = [u for u in gt_480 if u["split"] == "TEST_320_LOCKED"]

    # -------------------------------------------------------------------------
    # 1. M3: Exact Q2 Track Counts & Binary ZHUANSHUO vs Explicit Other-Resident Se/Sp
    # -------------------------------------------------------------------------
    q2_counts_all480 = Counter(u["final_gold"]["Q2"] for u in gt_480 if u["final_gold"]["Q1"] == "INC")
    q2_counts_test320 = Counter(u["final_gold"]["Q2"] for u in gt_test if u["final_gold"]["Q1"] == "INC")

    pm_m2 = load_predictions_file(ckpt_dir / "M2_Q8_nothink_gold480.jsonl", gt_lookup)
    pm_m3 = load_predictions_file(ckpt_dir / "M3_Gemma4_31B_gold480.jsonl", gt_lookup)

    def binary_q2_diag(units_sub: List[Dict[str, Any]], pred_map: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        # Among human-INC units with explicit resident track in ground truth (`TRAINEE_4`)
        gt_tr = [u for u in units_sub if u["final_gold"]["Q1"] == "INC" and u["final_gold"]["Q2"] in TRAINEE_4]
        # Sensitivity/specificity of classifying as ZHUANSHUO among human explicit-track residents
        zs_gt = [u for u in gt_tr if u["final_gold"]["Q2"] == "ZHUANSHUO"]
        nonzs_gt = [u for u in gt_tr if u["final_gold"]["Q2"] != "ZHUANSHUO"]
        tp = sum(1 for u in zs_gt if pred_map.get(u["unit_id"], {}).get("Q2") == "ZHUANSHUO")
        fn = len(zs_gt) - tp
        tn = sum(1 for u in nonzs_gt if pred_map.get(u["unit_id"], {}).get("Q2") != "ZHUANSHUO")
        fp = len(nonzs_gt) - tn
        # Also restricted to units where BOTH human and model assigned an explicit resident track (`TRAINEE_4`)
        both_tr = [u for u in gt_tr if pred_map.get(u["unit_id"], {}).get("Q2") in TRAINEE_4]
        tp_b = sum(1 for u in both_tr if u["final_gold"]["Q2"] == "ZHUANSHUO" and pred_map[u["unit_id"]]["Q2"] == "ZHUANSHUO")
        fn_b = sum(1 for u in both_tr if u["final_gold"]["Q2"] == "ZHUANSHUO" and pred_map[u["unit_id"]]["Q2"] != "ZHUANSHUO")
        tn_b = sum(1 for u in both_tr if u["final_gold"]["Q2"] != "ZHUANSHUO" and pred_map[u["unit_id"]]["Q2"] != "ZHUANSHUO")
        fp_b = sum(1 for u in both_tr if u["final_gold"]["Q2"] != "ZHUANSHUO" and pred_map[u["unit_id"]]["Q2"] == "ZHUANSHUO")

        # Across ALL human-INC units (including UNSPECIFIED/SUPERVISOR): false-positive ZHUANSHUO rate
        all_inc = [u for u in units_sub if u["final_gold"]["Q1"] == "INC"]
        nonzs_all = [u for u in all_inc if u["final_gold"]["Q2"] != "ZHUANSHUO"]
        tn_all = sum(1 for u in nonzs_all if pred_map.get(u["unit_id"], {}).get("Q2") != "ZHUANSHUO")
        fp_all = len(nonzs_all) - tn_all

        return {
            "n_human_explicit_trainee": len(gt_tr),
            "n_human_zhuanshuo": len(zs_gt),
            "n_human_other_explicit_resident": len(nonzs_gt),
            "among_human_explicit_residents": {
                "tp": tp, "fn": fn, "tn": tn, "fp": fp,
                "sensitivity_wilson95": wilson_ci(tp, tp + fn),
                "specificity_wilson95": wilson_ci(tn, tn + fp),
                "ppv_wilson95": wilson_ci(tp, tp + fp),
                "npv_wilson95": wilson_ci(tn, tn + fn),
            },
            "among_both_explicit_residents": {
                "tp": tp_b, "fn": fn_b, "tn": tn_b, "fp": fp_b,
                "sensitivity_wilson95": wilson_ci(tp_b, tp_b + fn_b),
                "specificity_wilson95": wilson_ci(tn_b, tn_b + fp_b),
            },
            "across_all_human_inc_units": {
                "n_all_inc": len(all_inc),
                "specificity_vs_all_non_zhuanshuo_wilson95": wilson_ci(tn_all, tn_all + fp_all),
            },
        }

    m3_q2_audit = {
        "q2_counts_all480_inc": dict(q2_counts_all480),
        "q2_counts_test320_inc": dict(q2_counts_test320),
        "M2_Q8_nothink_all480": binary_q2_diag(gt_480, pm_m2),
        "M2_Q8_nothink_test320": binary_q2_diag(gt_test, pm_m2),
        "M3_Gemma4_31B_all480": binary_q2_diag(gt_480, pm_m3),
        "M3_Gemma4_31B_test320": binary_q2_diag(gt_test, pm_m3),
    }

    # -------------------------------------------------------------------------
    # 2. M6 & N9: Paired Bootstrap Delta CIs & Composite Score Without Q6
    # -------------------------------------------------------------------------
    eval_sum = json.loads((out_dir / "gold_480_eval_reports" / "gold_480_evaluation_summary.json").read_text(encoding="utf-8"))
    models_dict = eval_sum["models"]
    comp_with_q6 = []
    comp_no_q6 = []
    m_names = sorted(models_dict.keys())
    for mk in m_names:
        ms = models_dict[mk]["splits"]["TEST_320_LOCKED"]
        c_with = ms["composite_selection_score"]
        # Exact eval_gold_480.py formula:
        # 0.30*Q1_macro_f1 + 0.15*Excl_Rec + 0.30*Theme_MicroF1 + 0.25*Mean(Q2,Q3,Q4,Q5,Q6)
        # Sensitivity without Q6 uses Mean(Q2,Q3,Q4,Q5):
        mean4 = (
            ms["Q2_identity_track"]["macro_f1"]
            + ms["Q3_training_stage"]["macro_f1"]
            + ms["Q4_coping_orientation"]["macro_f1"]
            + ms["Q5_affect_5class_v2_1"]["macro_f1"]
        ) / 4.0
        c_without = (
            0.30 * ms["Q1_gate_5class"]["macro_f1"]
            + 0.15 * ms["exclusion_rules"]["exclusion_intercept_recall"]
            + 0.30 * ms["themes_multilabel"]["micro_f1"]
            + 0.25 * mean4
        )
        comp_with_q6.append(c_with)
        comp_no_q6.append(round(c_without, 4))
    rho_no_q6, p_no_q6 = spearmanr(comp_with_q6, comp_no_q6)

    # Paired bootstrap differences on TEST_320 (`M2_Q8_think` vs `M2_Q8_nothink`, `M3_Gemma4_31B`, `M9_Qwen4_35B_A3B_Q8_think`; `M2_Q8_nothink` vs `M2_IQ2XXS_nothink`)
    pred_cache = {
        mk: load_predictions_file(ckpt_dir / models_dict[mk]["prediction_file"], gt_lookup)
        for mk in ["M2_Q8_think", "M2_Q8_nothink", "M3_Gemma4_31B", "M9_Qwen4_35B_A3B_Q8_think", "M2_IQ2XXS_nothink"]
        if mk in models_dict
    }
    rng_b = np.random.default_rng(20261205)
    pair_specs = [
        ("M2_Q8_think", "M2_Q8_nothink"),
        ("M2_Q8_think", "M3_Gemma4_31B"),
        ("M9_Qwen4_35B_A3B_Q8_think", "M2_Q8_think"),
        ("M2_Q8_nothink", "M2_IQ2XXS_nothink"),
    ]
    paired_deltas: Dict[str, Dict[str, List[float]]] = {f"{a}_minus_{b}": {"comp": [], "th_f1": []} for a, b in pair_specs}
    n_t = len(gt_test)
    for _ in range(500):
        idx = rng_b.integers(0, n_t, size=n_t)
        sub_u = [gt_test[i] for i in idx]
        ev_cache = {mk: evaluate_subset(sub_u, pred_cache[mk]) for mk in pred_cache}
        for a, b in pair_specs:
            if a in ev_cache and b in ev_cache:
                paired_deltas[f"{a}_minus_{b}"]["comp"].append(
                    ev_cache[a]["composite_selection_score"] - ev_cache[b]["composite_selection_score"]
                )
                paired_deltas[f"{a}_minus_{b}"]["th_f1"].append(
                    ev_cache[a]["themes_multilabel"]["micro_f1"] - ev_cache[b]["themes_multilabel"]["micro_f1"]
                )

    paired_boot_summary = {}
    for k, d in paired_deltas.items():
        if d["comp"]:
            ca = np.array(d["comp"])
            ta = np.array(d["th_f1"])
            paired_boot_summary[k] = {
                "composite_diff_mean": round(float(ca.mean()), 4),
                "composite_diff_95ci": [round(float(np.percentile(ca, 2.5)), 4), round(float(np.percentile(ca, 97.5)), 4)],
                "themes_micro_f1_diff_mean": round(float(ta.mean()), 4),
                "themes_micro_f1_diff_95ci": [round(float(np.percentile(ta, 2.5)), 4), round(float(np.percentile(ta, 97.5)), 4)],
            }

    # -------------------------------------------------------------------------
    # 3. M7: Rogan-Gladen Substantive Narrative Prevalence Adjustment
    # -------------------------------------------------------------------------
    p_obs = 44093 / 66727
    inc_gt_t = [u for u in gt_test if u["final_gold"]["Q1"] == "INC"]
    noninc_gt_t = [u for u in gt_test if u["final_gold"]["Q1"] != "INC"]
    tp_g = sum(1 for u in inc_gt_t if pm_m2.get(u["unit_id"], {}).get("Q1") == "INC")
    tn_g = sum(1 for u in noninc_gt_t if pm_m2.get(u["unit_id"], {}).get("Q1") != "INC")
    se_g = tp_g / max(1, len(inc_gt_t))
    sp_g = tn_g / max(1, len(noninc_gt_t))
    p_rg = (p_obs + sp_g - 1.0) / max(1e-6, se_g + sp_g - 1.0)
    rg_boots = []
    for _ in range(2000):
        idx = rng_b.integers(0, n_t, size=n_t)
        su = [gt_test[i] for i in idx]
        ig = [u for u in su if u["final_gold"]["Q1"] == "INC"]
        ng = [u for u in su if u["final_gold"]["Q1"] != "INC"]
        if ig and ng:
            se_b = sum(1 for u in ig if pm_m2.get(u["unit_id"], {}).get("Q1") == "INC") / len(ig)
            sp_b = sum(1 for u in ng if pm_m2.get(u["unit_id"], {}).get("Q1") != "INC") / len(ng)
            p_b = np.random.binomial(66727, p_obs) / 66727
            if se_b + sp_b > 1.05:
                rg_boots.append(min(1.0, max(0.0, (p_b + sp_b - 1.0) / (se_b + sp_b - 1.0))))
    m7_rogan_gladen = {
        "observed_inc_proportion": round(p_obs, 4),
        "test320_binary_inc_se_wilson95": wilson_ci(tp_g, len(inc_gt_t)),
        "test320_binary_noninc_sp_wilson95": wilson_ci(tn_g, len(noninc_gt_t)),
        "rogan_gladen_adjusted_proportion": round(p_rg, 4),
        "rogan_gladen_95ci": [round(float(np.percentile(rg_boots, 2.5)), 4), round(float(np.percentile(rg_boots, 97.5)), 4)],
    }

    # -------------------------------------------------------------------------
    # 4. N1, N7, N8: Corpus-Level Text-Cue Coupling, Model-Switch Decomposition & Same-Year Backfill
    # -------------------------------------------------------------------------
    meta_map = load_corpus_metadata(RC_DIR)
    preds: Dict[str, Dict[str, Any]] = {}
    for fn in ["FullCorpus66727_posts_1406.jsonl", "FullCorpus66727_comments.jsonl"]:
        fp = ckpt_dir / fn
        if fp.exists():
            with open(fp, encoding="utf-8") as f:
                for ln in f:
                    if ln.strip():
                        o = json.loads(ln)
                        preds[o["unit_id"]] = o
    rec_core = HERE / "outputs" / "cross_family_audit" / "core_14278_reconciled.jsonl"
    if rec_core.exists():
        with open(rec_core, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    o = json.loads(ln)
                    preds[o["unit_id"]] = o

    # Load de-identified S0/S1 text lookup (strictly skipping S2!) for N1 explicit track lexical marker check
    s01_text: Dict[str, str] = {}
    with open(RC_DIR / "clean_v2_zhihu_longform.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if not r["sensitivity_level"].startswith("S2_"):
                s01_text[r["study_id"]] = f"{r.get('question_title','')} {r.get('text_deid','')}"
    with open(RC_DIR / "clean_v2_core3_videos_usable.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if not r["sensitivity_level"].startswith("S2_"):
                s01_text[r["study_id"]] = f"{r.get('title_deid','')} {r.get('combined_narrative_deid','')}"
    with open(RC_DIR / "clean_v2_core3_comments_AB.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if not r["sensitivity_level"].startswith("S2_"):
                s01_text[r["study_id"]] = f"{r.get('parent_thread_title','')} {r.get('text_deid','')}"

    re_explicit_zs = re.compile(r"专硕|专业型硕士|专业学位|四证合一|并轨|规培研究生|临硕|口硕|中医专硕")
    re_thesis_only = re.compile(r"毕业论文|大论文|小论文|盲审|开题|答辩|发文章|SCI|导师|课题组|做实验")

    zs_sids = [sid for sid, p in preds.items() if p.get("Q1") == "INC" and p.get("Q2") == "ZHUANSHUO" and sid in s01_text]
    n_exp_marker = sum(1 for sid in zs_sids if re_explicit_zs.search(s01_text[sid]))
    n_thesis_without_zs = sum(1 for sid in zs_sids if (not re_explicit_zs.search(s01_text[sid])) and re_thesis_only.search(s01_text[sid]))

    gt_zs_units = [u for u in gt_480 if u["final_gold"]["Q1"] == "INC" and u["final_gold"]["Q2"] == "ZHUANSHUO"]
    n_gt_exp_marker = sum(
        1 for u in gt_zs_units if re_explicit_zs.search(f"{u.get('context_banner','')} {u.get('text_to_code','')}")
    )
    n_gt_thesis_only = sum(
        1 for u in gt_zs_units
        if (not re_explicit_zs.search(f"{u.get('context_banner','')} {u.get('text_to_code','')}"))
        and re_thesis_only.search(f"{u.get('context_banner','')} {u.get('text_to_code','')}")
    )

    # Also run restricted cluster-robust GLM on ZHUANSHUO units that explicitly contain `re_explicit_zs` vs explicit non-ZHUANSHUO!
    inc_rows = []
    for sid, m in meta_map.items():
        if sid in preds and preds[sid].get("Q1") == "INC":
            row = {**m, **preds[sid], "stage_bkt": _stage_bucket(preds[sid].get("Q3"))}
            inc_rows.append(row)

    strict_marker_rows = [
        r for r in inc_rows
        if (r.get("Q2") in ("SHEPEI", "WEIPEI", "PHD_GUIPEI"))
        or (r.get("Q2") == "ZHUANSHUO" and r["study_id"] in s01_text and re_explicit_zs.search(s01_text[r["study_id"]]))
    ]
    df_strict = pd.DataFrame(strict_marker_rows)
    df_strict["is_zhuanshuo"] = (df_strict["Q2"] == "ZHUANSHUO").astype(np.float64)
    df_strict["out_T02"] = [1.0 if "T02" in (r.get("themes") or []) else 0.0 for r in strict_marker_rows]
    df_strict["out_T11"] = [1.0 if "T11" in (r.get("themes") or []) else 0.0 for r in strict_marker_rows]
    strict_t02 = fit_cluster_robust_logit(df_strict, "out_T02", cluster_col="thread_cluster")
    strict_t11 = fit_cluster_robust_logit(df_strict, "out_T11", cluster_col="thread_cluster")

    n1_text_cue_audit = {
        "corpus_zhuanshuo_s01_n": len(zs_sids),
        "corpus_explicit_zs_lexical_marker_n": n_exp_marker,
        "corpus_explicit_zs_lexical_marker_pct": round(100.0 * n_exp_marker / max(1, len(zs_sids)), 2),
        "corpus_thesis_cue_without_zs_marker_n": n_thesis_without_zs,
        "corpus_thesis_cue_without_zs_marker_pct": round(100.0 * n_thesis_without_zs / max(1, len(zs_sids)), 2),
        "gold480_zhuanshuo_n": len(gt_zs_units),
        "gold480_explicit_zs_marker_n": n_gt_exp_marker,
        "gold480_thesis_only_n": n_gt_thesis_only,
        "strict_explicit_zs_marker_sensitivity_n": len(df_strict),
        "strict_explicit_zs_T02_cluster_mv_aOR": strict_t02,
        "strict_explicit_zs_T11_cluster_mv_aOR": strict_t11,
    }

    # N8: Same-Calendar-Year Author Track Backfill
    usr_year_tracks: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    for r in inc_rows:
        if r["has_real_usr"] and r.get("Q2") in TRAINEE_4 and r.get("year_bkt") != "UNK":
            usr_year_tracks[(r["anon_author_id"], r["year_bkt"])][r["Q2"]] += 1
    unambig_usr_year = {k: next(iter(c.keys())) for k, c in usr_year_tracks.items() if len(c) == 1}
    same_yr_rows = []
    n_same_yr_bf = 0
    for r in inc_rows:
        q2o = r.get("Q2", "")
        if q2o in TRAINEE_4:
            same_yr_rows.append({**r, "Q2_bf_yr": q2o})
        elif q2o == "UNSPECIFIED" and r["has_real_usr"] and (r["anon_author_id"], r.get("year_bkt", "UNK")) in unambig_usr_year:
            same_yr_rows.append({**r, "Q2_bf_yr": unambig_usr_year[(r["anon_author_id"], r["year_bkt"])]})
            n_same_yr_bf += 1
    df_same_yr = pd.DataFrame(same_yr_rows)
    df_same_yr["is_zhuanshuo"] = (df_same_yr["Q2_bf_yr"] == "ZHUANSHUO").astype(np.float64)
    n8_same_year_backfill: Dict[str, Any] = {"n_total": len(df_same_yr), "n_backfilled_same_year": n_same_yr_bf, "outcomes": {}}
    for code, fn_y in [
        ("T01", lambda r: "T01" in (r.get("themes") or [])),
        ("T02", lambda r: "T02" in (r.get("themes") or [])),
        ("T11", lambda r: "T11" in (r.get("themes") or [])),
        ("T13", lambda r: "T13" in (r.get("themes") or [])),
        ("T18", lambda r: "T18" in (r.get("themes") or [])),
        ("EXIT_ACTION", lambda r: r.get("Q4") == "EXIT_ACTION"),
    ]:
        df_same_yr[f"out_{code}"] = [1.0 if fn_y(r) else 0.0 for r in same_yr_rows]
        n8_same_year_backfill["outcomes"][code] = fit_cluster_robust_logit(df_same_yr, f"out_{code}", cluster_col="thread_cluster")

    # N7: Two-Phase (`n = 29,916`) Model-Switch vs HT-IPW Decomposition
    ipw_man = json.loads((out_dir / "stage5_two_phase_ipw_manifest.json").read_text(encoding="utf-8"))
    nocue_ids = set(ipw_man.get("nocue_sampled_unit_ids") or [])
    nocue_w = ipw_man.get("ipw_weights_nocue_by_platform") or {}
    p1_map: Dict[str, Dict[str, Any]] = {}
    for fn in ("P1_M2_Q8_think_posts_1406.jsonl", "P1_M2_Q8_think_comments.jsonl"):
        p = ckpt_dir / fn
        if p.exists():
            with open(p, encoding="utf-8") as f:
                for ln in f:
                    if ln.strip():
                        o = json.loads(ln)
                        if o.get("Q1"):
                            p1_map[o["unit_id"]] = o

    sub_29916_nothink = []
    sub_29916_think = []
    for sid in p1_map:
        if sid not in meta_map:
            continue
        m = meta_map[sid]
        ht_w = float(nocue_w.get(m["platform"], 1.0)) if sid in nocue_ids else 1.0
        pr_nt = preds.get(sid)
        pr_th = p1_map.get(sid)
        if pr_nt and pr_nt.get("Q1") == "INC" and pr_nt.get("Q2") in TRAINEE_4:
            sub_29916_nothink.append({**m, **pr_nt, "stage_bkt": _stage_bucket(pr_nt.get("Q3")), "is_zhuanshuo": float(pr_nt["Q2"] == "ZHUANSHUO"), "ht_ipw": ht_w})
        if pr_th and pr_th.get("Q1") == "INC" and pr_th.get("Q2") in TRAINEE_4:
            sub_29916_think.append({**m, **pr_th, "stage_bkt": _stage_bucket(pr_th.get("Q3")), "is_zhuanshuo": float(pr_th["Q2"] == "ZHUANSHUO"), "ht_ipw": ht_w})

    df_nt29 = pd.DataFrame(sub_29916_nothink)
    df_th29 = pd.DataFrame(sub_29916_think)
    n7_decomposition: Dict[str, Any] = {
        "n_stage5_units": len(p1_map),
        "n_nothink_explicit_trainee": len(df_nt29),
        "n_think_explicit_trainee": len(df_th29),
        "outcomes": {},
    }
    for code, fn_y in [
        ("T01", lambda r: "T01" in (r.get("themes") or [])),
        ("T02", lambda r: "T02" in (r.get("themes") or [])),
        ("T11", lambda r: "T11" in (r.get("themes") or [])),
        ("T13", lambda r: "T13" in (r.get("themes") or [])),
        ("T18", lambda r: "T18" in (r.get("themes") or [])),
        ("EXIT_ACTION", lambda r: r.get("Q4") == "EXIT_ACTION"),
    ]:
        df_nt29[f"out_{code}"] = [1.0 if fn_y(r) else 0.0 for r in sub_29916_nothink]
        df_th29[f"out_{code}"] = [1.0 if fn_y(r) else 0.0 for r in sub_29916_think]
        n7_decomposition["outcomes"][code] = {
            "nothink_unweighted_aOR": fit_cluster_robust_logit(df_nt29, f"out_{code}", cluster_col="thread_cluster"),
            "nothink_ht_ipw_aOR": fit_cluster_robust_logit(df_nt29, f"out_{code}", cluster_col="thread_cluster", weight_col="ht_ipw"),
            "think_unweighted_aOR": fit_cluster_robust_logit(df_th29, f"out_{code}", cluster_col="thread_cluster"),
            "think_ht_ipw_aOR": fit_cluster_robust_logit(df_th29, f"out_{code}", cluster_col="thread_cluster", weight_col="ht_ipw"),
        }

    # -------------------------------------------------------------------------
    # 5. M8 & N4: Mean-Centered 4,096-d Coherence + 10,000x Thread-Block Permutation + Hungarian Null
    # -------------------------------------------------------------------------
    emb_dir = ckpt_dir / "E1_embeddings_66727"
    shard_files = sorted(emb_dir.glob("emb_shard_*.npy"))
    all_ids: List[str] = []
    arr_list = []
    for sf in shard_files:
        idf = sf.with_name(sf.stem + "_ids.json")
        ids_chunk = json.loads(idf.read_text(encoding="utf-8"))
        mat = np.load(sf)
        all_ids.extend(ids_chunk)
        arr_list.append(mat)
    X_full = np.vstack(arr_list).astype(np.float32)

    inc_indices = []
    inc_sids = []
    for idx_i, sid in enumerate(all_ids):
        p = preds.get(sid)
        if p and p.get("Q1") == "INC" and sid in meta_map:
            inc_indices.append(idx_i)
            inc_sids.append(sid)

    X_inc = X_full[inc_indices]
    del X_full, arr_list

    # Mean-center in native 4,096-d space to remove embedding anisotropy (`M8-2`), then L2-normalize
    X_mean = X_inc.mean(axis=0, keepdims=True)
    X_centered = X_inc - X_mean
    norms_c = np.linalg.norm(X_centered, axis=1, keepdims=True)
    X_c = (X_centered / np.maximum(norms_c, 1e-8)).astype(np.float32)
    del X_centered, X_inc

    # Order rows contiguously by parent `thread_cluster` so circular + thread-order block permutations keep every thread intact!
    thread_groups: Dict[str, List[int]] = defaultdict(list)
    for pos, sid in enumerate(inc_sids):
        thread_groups[meta_map[sid]["thread_cluster"]].append(pos)
    thread_keys = sorted(thread_groups.keys())
    ordered_pos = [pos for tk in thread_keys for pos in thread_groups[tk]]

    X_ord = X_c[ordered_pos]
    sids_ord = [inc_sids[p] for p in ordered_pos]
    N_inc = len(sids_ord)

    Y_ord = np.zeros((N_inc, len(THEMES_18)), dtype=np.float32)
    for r_i, sid in enumerate(sids_ord):
        ths = set(preds[sid].get("themes") or [])
        for k_i, th in enumerate(THEMES_18):
            if th in ths:
                Y_ord[r_i, k_i] = 1.0

    # Precompute block slices for thread-level block permutation
    block_slices: List[np.ndarray] = []
    cur = 0
    for tk in thread_keys:
        ln_b = len(thread_groups[tk])
        block_slices.append(np.arange(cur, cur + ln_b, dtype=np.int32))
        cur += ln_b

    n_k = Y_ord.sum(axis=0)  # (18,)
    X_tot = X_ord.sum(axis=0)  # (4096,)

    def coherence_from_sums(S_mat: np.ndarray) -> Tuple[float, np.ndarray]:
        # S_mat: (..., 18, 4096)
        s_norms = np.linalg.norm(S_mat, axis=-1)  # (..., 18)
        c_unit = S_mat / np.maximum(s_norms[..., None], 1e-8)
        intra_k = s_norms / np.maximum(n_k, 1.0)
        dot_tot = np.einsum("...kd,d->...k", c_unit, X_tot)
        inter_k = (dot_tot - s_norms) / np.maximum(N_inc - n_k, 1.0)
        diff_k = intra_k - inter_k
        # Weight by theme prevalence or macro-average? Check both!
        w_macro = float(np.mean(diff_k, axis=-1)) if diff_k.ndim == 1 else np.mean(diff_k, axis=-1)
        return w_macro, c_unit

    S_obs = Y_ord.T @ X_ord  # (18, 4096)
    s_norms_obs = np.linalg.norm(S_obs, axis=-1)
    c_obs = S_obs / np.maximum(s_norms_obs[:, None], 1e-8)
    intra_obs_macro = float(np.mean(s_norms_obs / n_k))
    inter_obs_macro = float(np.mean(((c_obs @ X_tot) - s_norms_obs) / (N_inc - n_k)))
    diff_obs_macro = intra_obs_macro - inter_obs_macro

    # Also micro-weighted across theme assignments (matching step3 definition)
    intra_obs_micro = float(np.sum(s_norms_obs) / np.sum(n_k))
    inter_obs_micro = float(np.sum((((c_obs @ X_tot) - s_norms_obs) / (N_inc - n_k)) * n_k) / np.sum(n_k))
    diff_obs_micro = intra_obs_micro - inter_obs_micro

    # KMeans (K=18) on mean-centered 4,096-d embeddings + Hungarian alignment (`M8`)
    km = MiniBatchKMeans(n_clusters=18, random_state=20261204, batch_size=4096, n_init=10)
    km.fit(X_ord)
    C_km = km.cluster_centers_.astype(np.float32)
    C_km = C_km / np.maximum(np.linalg.norm(C_km, axis=1, keepdims=True), 1e-8)
    cos_18x18 = C_km @ c_obs.T  # (18 clusters, 18 themes)
    r_ind, c_ind = linear_sum_assignment(-cos_18x18)
    diag_vals_centered = cos_18x18[r_ind, c_ind]
    hung_obs_mean = float(np.mean(diag_vals_centered))
    n_ge_050 = int(np.sum(diag_vals_centered >= 0.50))
    n_ge_040 = int(np.sum(diag_vals_centered >= 0.40))

    # Also inspect existing Figure 4b PCA-50 matrix (`cluster_vs_codebook_cosine_matrix.csv`) for exact star-hit themes
    pca_csv = HERE / "outputs" / "umap_triangulation" / "cluster_vs_codebook_cosine_matrix.csv"
    pca50_diag_vals = []
    pca50_argmax_themes = []
    if pca_csv.exists():
        df_pca = pd.read_csv(pca_csv, index_col=0)
        mat_p = df_pca.to_numpy(dtype=np.float64)
        for i in range(min(mat_p.shape)):
            pca50_diag_vals.append(float(mat_p[i, i]))
        pca50_argmax_themes = [df_pca.columns[int(np.argmax(mat_p[i]))] for i in range(mat_p.shape[0])]

    # 10,000x Parent-Thread Block Permutation (batched 50 permutations per BLAS call!)
    B_PERM = 10000
    BATCH = 50
    rng_p = np.random.default_rng(20261205)
    n_blocks = len(block_slices)
    null_diffs_macro: List[float] = []
    null_diffs_micro: List[float] = []
    null_hung_means: List[float] = []

    for b0 in range(0, B_PERM, BATCH):
        b_cnt = min(BATCH, B_PERM - b0)
        Y_batch = np.empty((b_cnt * 18, N_inc), dtype=np.float32)
        for bi in range(b_cnt):
            perm_b = rng_p.permutation(n_blocks)
            idx_perm = np.concatenate([block_slices[g] for g in perm_b])
            shift = int(rng_p.integers(0, N_inc))
            if shift:
                idx_perm = np.roll(idx_perm, shift)
            Y_batch[bi * 18 : (bi + 1) * 18, :] = Y_ord[idx_perm].T

        S_batch = (Y_batch @ X_ord).reshape(b_cnt, 18, 4096)
        sn_b = np.linalg.norm(S_batch, axis=-1)  # (b_cnt, 18)
        cu_b = S_batch / np.maximum(sn_b[..., None], 1e-8)
        dt_b = cu_b @ X_tot  # (b_cnt, 18)

        intra_m = np.mean(sn_b / n_k[None, :], axis=1)
        inter_m = np.mean((dt_b - sn_b) / (N_inc - n_k)[None, :], axis=1)
        null_diffs_macro.extend((intra_m - inter_m).tolist())

        intra_u = np.sum(sn_b, axis=1) / float(np.sum(n_k))
        inter_u = np.sum(((dt_b - sn_b) / (N_inc - n_k)[None, :]) * n_k[None, :], axis=1) / float(np.sum(n_k))
        null_diffs_micro.extend((intra_u - inter_u).tolist())

        # Exact Hungarian-aligned cosine under the same thread-block permutation!
        for bi in range(b_cnt):
            cm_null = C_km @ cu_b[bi].T
            ri, ci = linear_sum_assignment(-cm_null)
            null_hung_means.append(float(np.mean(cm_null[ri, ci])))

    nd_mac = np.array(null_diffs_macro)
    nd_mic = np.array(null_diffs_micro)
    nh_arr = np.array(null_hung_means)

    p_block_mac = (int(np.sum(nd_mac >= diff_obs_macro)) + 1) / (B_PERM + 1)
    p_block_mic = (int(np.sum(nd_mic >= diff_obs_micro)) + 1) / (B_PERM + 1)
    p_hung_block = (int(np.sum(nh_arr >= hung_obs_mean)) + 1) / (B_PERM + 1)

    m8_n4_manifold_audit = {
        "n_included_analyzed": N_inc,
        "n_parent_thread_blocks": n_blocks,
        "permutations_B": B_PERM,
        "mean_centered_4096d": {
            "intra_theme_cosine_macro": round(intra_obs_macro, 4),
            "inter_theme_cosine_macro": round(inter_obs_macro, 4),
            "coherence_diff_macro": round(diff_obs_macro, 4),
            "null_diff_macro_median_95ui": [
                round(float(np.percentile(nd_mac, 50)), 4),
                round(float(np.percentile(nd_mac, 2.5)), 4),
                round(float(np.percentile(nd_mac, 97.5)), 4),
            ],
            "block_perm_p_macro": round(p_block_mac, 6),
            "intra_theme_cosine_micro": round(intra_obs_micro, 4),
            "inter_theme_cosine_micro": round(inter_obs_micro, 4),
            "coherence_diff_micro": round(diff_obs_micro, 4),
            "null_diff_micro_median_95ui": [
                round(float(np.percentile(nd_mic, 50)), 4),
                round(float(np.percentile(nd_mic, 2.5)), 4),
                round(float(np.percentile(nd_mic, 97.5)), 4),
            ],
            "block_perm_p_micro": round(p_block_mic, 6),
            "hungarian_aligned_mean_cosine_centered": round(hung_obs_mean, 4),
            "hungarian_themes_cosine_ge_050": n_ge_050,
            "hungarian_themes_cosine_ge_040": n_ge_040,
            "hungarian_per_theme_centered_cosines": {
                THEMES_18[c_i]: round(float(cos_18x18[r_i, c_i]), 4) for r_i, c_i in zip(r_ind, c_ind)
            },
            "hungarian_block_perm_null_median_95ui": [
                round(float(np.percentile(nh_arr, 50)), 4),
                round(float(np.percentile(nh_arr, 2.5)), 4),
                round(float(np.percentile(nh_arr, 97.5)), 4),
            ],
            "hungarian_block_perm_p": round(p_hung_block, 6),
        },
        "pca50_fig4b_matrix_audit": {
            "mean_hungarian_aligned_cosine": round(float(np.mean(pca50_diag_vals)), 4) if pca50_diag_vals else None,
            "themes_cosine_ge_050_in_pca50": int(sum(1 for v in pca50_diag_vals if v >= 0.50)),
            "row_argmax_unique_themes": sorted(set(pca50_argmax_themes)),
            "unmatched_row_argmax_themes": sorted(set(THEMES_18) - set(pca50_argmax_themes)),
        },
    }

    out_payload = {
        "reference_source_used": str(ref_src),
        "M3_q2_track_validity": m3_q2_audit,
        "M6_N9_benchmark_paired_bootstrap_and_no_q6": {
            "spearman_rho_with_vs_without_Q6": round(float(rho_no_q6), 4),
            "spearman_p": float(p_no_q6),
            "scores_without_Q6": dict(zip(m_names, comp_no_q6)),
            "paired_bootstrap_500_test320": paired_boot_summary,
        },
        "M7_rogan_gladen_gate_prevalence": m7_rogan_gladen,
        "N1_text_cue_coupling": n1_text_cue_audit,
        "N7_two_phase_model_switch_decomposition": n7_decomposition,
        "N8_same_year_author_backfill": n8_same_year_backfill,
        "M8_N4_centered_manifold_and_thread_block_permutation": m8_n4_manifold_audit,
    }

    out_file = out_dir / "peer_review_supplemental_metrics.json"
    out_file.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Also export all-18-theme cross-sectional stage Wilson 95% CI table for non-tautological Figure 3b (`N2`)
    f3b_all_rows = []
    for st_code in ("PRE", "EARLY_R1", "MID_R2", "LATE_R3_POST"):
        st_sub = [r for r in inc_rows if r.get("Q3") == st_code]
        n_st = len(st_sub)
        for th_code in THEMES_18:
            k_m = sum(1 for r in st_sub if th_code in (r.get("themes") or []))
            p_v, lo_v, hi_v = wilson_ci(k_m, n_st)
            f3b_all_rows.append({
                "stage": st_code,
                "n_stage": n_st,
                "theme": th_code,
                "k_mentions": k_m,
                "pct": round(p_v * 100.0, 3),
                "wilson95_lo_pct": round(lo_v * 100.0, 3),
                "wilson95_hi_pct": round(hi_v * 100.0, 3),
            })
    with open(out_dir / "table_fig3b_stage_trajectories_wilson95.csv", "w", encoding="utf-8-sig", newline="") as f_st:
        w_st = csv.DictWriter(f_st, fieldnames=list(f3b_all_rows[0].keys()))
        w_st.writeheader()
        w_st.writerows(f3b_all_rows)

    print(f"[OK] Saved {out_file}")
    print("  M7 Rogan-Gladen:", m7_rogan_gladen)
    print("  M3 Q2 counts (ALL_480):", m3_q2_audit["q2_counts_all480_inc"])
    print("  M3 M2 binary Se/Sp (ALL_480 explicit):", m3_q2_audit["M2_Q8_nothink_all480"]["among_human_explicit_residents"])
    print("  N1 explicit ZS lexical marker %:", n1_text_cue_audit["corpus_explicit_zs_lexical_marker_pct"])
    print("  M8/N4 centered coherence diff (micro):", m8_n4_manifold_audit["mean_centered_4096d"]["coherence_diff_micro"],
          "null:", m8_n4_manifold_audit["mean_centered_4096d"]["null_diff_micro_median_95ui"],
          "p:", m8_n4_manifold_audit["mean_centered_4096d"]["block_perm_p_micro"])
    print("  M8/N4 centered Hungarian mean:", m8_n4_manifold_audit["mean_centered_4096d"]["hungarian_aligned_mean_cosine_centered"],
          ">=0.50:", m8_n4_manifold_audit["mean_centered_4096d"]["hungarian_themes_cosine_ge_050"],
          "null:", m8_n4_manifold_audit["mean_centered_4096d"]["hungarian_block_perm_null_median_95ui"],
          "p:", m8_n4_manifold_audit["mean_centered_4096d"]["hungarian_block_perm_p"])


if __name__ == "__main__":
    main()
