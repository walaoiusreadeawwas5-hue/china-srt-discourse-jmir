#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Post-G4 Module 1C: Verified Human Gold_480 / Test_320 Benchmark Evaluator.
- Active Mode 1 (Default while 2nd clinician completes /test320):
  Evaluates all 16 open-weights LLM checkpoints (`M1`-`M11`) against verified blind resident coder 1
  (Blind Resident Coder 1, `clinician1_blind_gold480.json`, 480/480 items; zero LLM or automated contamination).
- Active Mode 2 (Auto-enabled once 2nd genuine clinician + third physician `KZ` complete adjudication):
  Reads `human_gold_480_v2_1_archive/Verified_DualHuman_20261205/adjudicated_final.json` and reports
  Dual-Clinician Blind IRR (`YW x C2`), `YW vs Adjudicated`, `C2 vs Adjudicated`, and all 16 LLM checkpoints.
"""
from __future__ import annotations

import csv
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
RC_DIR = HERE.parent
BUNDLE_DIR = RC_DIR / "colab_g4_bundle"
sys.path.insert(0, str(BUNDLE_DIR))

from eval_gold_480 import (  # noqa: E402
    Q1_ENUM,
    Q2_ENUM,
    Q3_ENUM,
    Q4_ENUM,
    Q5_4CLASS_ENUM,
    Q5_ENUM,
    Q6_4CLASS_ENUM,
    Q6_ENUM,
    bootstrap_subset_95ci,
    collapse_q6_4class,
    evaluate_subset,
    load_predictions_file,
    nominal_kappa_and_ac1,
)
from schemas_and_prompts import normalize_and_validate_record  # noqa: E402

V21_DIR = RC_DIR.parent / "human_benchmark_workspace" / "blind_annotation_v2_1"
CODER1_SRC = V21_DIR / "collected_480" / "clinician1_blind_gold480.json"

VERIFIED_DUAL_DIR = RC_DIR / "human_gold_480_v2_1_archive" / "Verified_DualHuman_20261205"
VERIFIED_C2_SRC = VERIFIED_DUAL_DIR / "clinician2_blind_final.json"
VERIFIED_ADJ_SRC = VERIFIED_DUAL_DIR / "adjudicated_final.json"

UNITS_JSON = RC_DIR / "gold_480_v2_1_final_units.json"
SPLIT_CSV = RC_DIR / "gold_480_dev_test_split.csv"

OUT_EVAL_DIR = HERE / "outputs" / "manuscript_tables" / "gold_480_eval_reports"
OUT_TBL_DIR = HERE / "outputs" / "manuscript_tables"


def load_norm_coder(path: Path) -> Dict[str, Dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, Dict[str, Any]] = {}
    for r in raw.get("records", []):
        uid = str(r["unit_id"])
        if not r.get("Q1"):
            continue
        is_cmt = bool(r.get("is_comment", False))
        q5 = str(r.get("Q5") or "")
        if q5 == "NEG" and r.get("has_irony") is True:
            q5 = "NEG_IRONY"
        cand = {
            "unit_id": uid,
            "Q1": r.get("Q1", ""),
            "Q2": r.get("Q2", "NA"),
            "Q3": r.get("Q3", "NA"),
            "Q4": r.get("Q4", "NA"),
            "Q5": q5 or "NA",
            "has_irony": bool(r.get("has_irony", False)),
            "Q6": r.get("Q6", "INDEPENDENT_UNCLEAR" if is_cmt else "NA"),
            "themes": r.get("themes") or [],
            "evidence_span": str(r.get("note") or "")[:55],
        }
        norm, _ = normalize_and_validate_record(cand, uid, is_cmt)
        if norm is not None:
            out[uid] = norm
    return out


def to_gt_units(base_units: List[Dict[str, Any]], label_map: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for u in base_units:
        uid = u["unit_id"]
        if uid not in label_map:
            continue
        hm = label_map[uid]
        q5_5c = hm.get("Q5", "")
        q5_4c = "NEG" if q5_5c == "NEG_IRONY" else q5_5c
        uc = dict(u)
        uc["final_gold"] = {
            "Q1": hm["Q1"],
            "Q2": hm.get("Q2", ""),
            "Q3": hm.get("Q3", ""),
            "Q4": hm.get("Q4", ""),
            "Q5": q5_5c,
            "Q5_5class": q5_5c,
            "Q5_4class": q5_4c,
            "has_irony": int(bool(hm.get("has_irony", 0)) or q5_5c == "NEG_IRONY"),
            "Q6": hm.get("Q6", ""),
            "themes": list(hm.get("themes") or []),
        }
        out.append(uc)
    return out


def compute_dual_human_irr(
    units: List[Dict[str, Any]],
    nw: Dict[str, Dict[str, Any]],
    nl: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    uids = [u["unit_id"] for u in units if u["unit_id"] in nw and u["unit_id"] in nl]
    q1_w = [nw[u]["Q1"] for u in uids]
    q1_l = [nl[u]["Q1"] for u in uids]
    q1_5c = nominal_kappa_and_ac1(q1_w, q1_l, Q1_ENUM)
    q1_bin = nominal_kappa_and_ac1(
        ["INC" if x == "INC" else "EX" for x in q1_w],
        ["INC" if x == "INC" else "EX" for x in q1_l],
        ["INC", "EX"],
    )
    both_inc = [u for u in uids if nw[u]["Q1"] == "INC" and nl[u]["Q1"] == "INC"]
    q2 = nominal_kappa_and_ac1([nw[u]["Q2"] for u in both_inc], [nl[u]["Q2"] for u in both_inc], Q2_ENUM)
    q3 = nominal_kappa_and_ac1([nw[u]["Q3"] for u in both_inc], [nl[u]["Q3"] for u in both_inc], Q3_ENUM)
    q4 = nominal_kappa_and_ac1([nw[u]["Q4"] for u in both_inc], [nl[u]["Q4"] for u in both_inc], Q4_ENUM)
    q5_5c = nominal_kappa_and_ac1([nw[u]["Q5"] for u in both_inc], [nl[u]["Q5"] for u in both_inc], Q5_ENUM)
    q5_4c = nominal_kappa_and_ac1(
        ["NEG" if nw[u]["Q5"] == "NEG_IRONY" else nw[u]["Q5"] for u in both_inc],
        ["NEG" if nl[u]["Q5"] == "NEG_IRONY" else nl[u]["Q5"] for u in both_inc],
        Q5_4CLASS_ENUM,
    )
    irony = nominal_kappa_and_ac1(
        [int(bool(nw[u].get("has_irony")) or nw[u]["Q5"] == "NEG_IRONY") for u in both_inc],
        [int(bool(nl[u].get("has_irony")) or nl[u]["Q5"] == "NEG_IRONY") for u in both_inc],
        [0, 1],
    )
    both_cmt = [u for u in both_inc if nw[u].get("Q6") not in ("", "NA", None) and nl[u].get("Q6") not in ("", "NA", None)]
    q6_8c = nominal_kappa_and_ac1([nw[u]["Q6"] for u in both_cmt], [nl[u]["Q6"] for u in both_cmt], Q6_ENUM)
    q6_4c = nominal_kappa_and_ac1(
        [collapse_q6_4class(nw[u]["Q6"]) for u in both_cmt],
        [collapse_q6_4class(nl[u]["Q6"]) for u in both_cmt],
        Q6_4CLASS_ENUM,
    )

    sub_units = [u for u in units if u["unit_id"] in uids]
    gt_l = to_gt_units(sub_units, nl)
    gt_w = to_gt_units(sub_units, nw)
    ev_w_vs_l = evaluate_subset(gt_l, nw)
    ev_l_vs_w = evaluate_subset(gt_w, nl)

    jacc = [
        len(set(nw[u]["themes"]) & set(nl[u]["themes"])) / max(1, len(set(nw[u]["themes"]) | set(nl[u]["themes"])))
        for u in both_inc
    ]
    return {
        "n_units": len(uids),
        "n_both_INC": len(both_inc),
        "n_both_INC_comments": len(both_cmt),
        "Q1_5class": {"po": q1_5c[0], "cohen_kappa": q1_5c[1], "gwet_ac1": q1_5c[2]},
        "Q1_binary": {"po": q1_bin[0], "cohen_kappa": q1_bin[1], "gwet_ac1": q1_bin[2]},
        "Q2_track": {"po": q2[0], "cohen_kappa": q2[1], "gwet_ac1": q2[2]},
        "Q3_stage": {"po": q3[0], "cohen_kappa": q3[1], "gwet_ac1": q3[2]},
        "Q4_coping": {"po": q4[0], "cohen_kappa": q4[1], "gwet_ac1": q4[2]},
        "Q5_5class": {"po": q5_5c[0], "cohen_kappa": q5_5c[1], "gwet_ac1": q5_5c[2]},
        "Q5_4class": {"po": q5_4c[0], "cohen_kappa": q5_4c[1], "gwet_ac1": q5_4c[2]},
        "has_irony": {"po": irony[0], "cohen_kappa": irony[1], "gwet_ac1": irony[2]},
        "Q6_8class": {"po": q6_8c[0], "cohen_kappa": q6_8c[1], "gwet_ac1": q6_4c[2]},
        "Q6_collapsed_4class": {"po": q6_4c[0], "cohen_kappa": q6_4c[1], "gwet_ac1": q6_4c[2]},
        "themes_multilabel": {
            "micro_f1": round((ev_w_vs_l["themes_multilabel"]["micro_f1"] + ev_l_vs_w["themes_multilabel"]["micro_f1"]) / 2, 4),
            "macro_f1": round((ev_w_vs_l["themes_multilabel"]["macro_f1"] + ev_l_vs_w["themes_multilabel"]["macro_f1"]) / 2, 4),
            "mean_jaccard": round(statistics.mean(jacc), 4) if jacc else 0.0,
            "jaccard_ge_05_rate": round(sum(x >= 0.5 for x in jacc) / max(1, len(jacc)), 4),
            "any_overlap_rate": round(sum(x > 0 for x in jacc) / max(1, len(jacc)), 4),
        },
        "pairwise_head_to_head_metrics": {
            "valid_schema_rate": 1.0,
            "Q1_accuracy": q1_5c[0],
            "Q1_cohen_kappa": q1_5c[1],
            "Q1_gwet_ac1": q1_5c[2],
            "exclusion_intercept_recall": round(
                (ev_w_vs_l["exclusion_rules"]["exclusion_intercept_recall"] + ev_l_vs_w["exclusion_rules"]["exclusion_intercept_recall"]) / 2,
                4,
            ),
            "themes_micro_f1": round((ev_w_vs_l["themes_multilabel"]["micro_f1"] + ev_l_vs_w["themes_multilabel"]["micro_f1"]) / 2, 4),
            "Q2_macro_f1": round((ev_w_vs_l["Q2_identity_track"]["macro_f1"] + ev_l_vs_w["Q2_identity_track"]["macro_f1"]) / 2, 4),
            "Q4_macro_f1": round((ev_w_vs_l["Q4_coping_orientation"]["macro_f1"] + ev_l_vs_w["Q4_coping_orientation"]["macro_f1"]) / 2, 4),
            "composite_selection_score": round(
                (ev_w_vs_l["composite_selection_score"] + ev_l_vs_w["composite_selection_score"]) / 2,
                4,
            ),
        },
    }


def make_flat_row(
    model_run: str,
    split_name: str,
    ev: Dict[str, Any],
    bci: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    def _ci_lo(k: str) -> Any:
        return bci[k][0] if (bci and k in bci) else ""

    def _ci_hi(k: str) -> Any:
        return bci[k][1] if (bci and k in bci) else ""

    return {
        "model_run": model_run,
        "split": split_name,
        "n_units": ev["n_units_in_split"],
        "valid_schema_rate": ev["valid_schema_rate"],
        "Q1_accuracy": ev["Q1_gate_5class"]["accuracy"],
        "Q1_macro_f1": ev["Q1_gate_5class"]["macro_f1"],
        "Q1_cohen_kappa": ev["Q1_gate_5class"]["cohen_kappa"],
        "Q1_gwet_ac1": ev["Q1_gate_5class"]["gwet_ac1"],
        "Q1_gwet_ac1_ci_lo": _ci_lo("Q1_gwet_ac1"),
        "Q1_gwet_ac1_ci_hi": _ci_hi("Q1_gwet_ac1"),
        "exclusion_intercept_recall": ev["exclusion_rules"]["exclusion_intercept_recall"],
        "exclusion_intercept_ci_lo": _ci_lo("exclusion_intercept_recall"),
        "exclusion_intercept_ci_hi": _ci_hi("exclusion_intercept_recall"),
        "exclusion_exact_recall": ev["exclusion_rules"]["exclusion_exact_recall"],
        "themes_micro_f1": ev["themes_multilabel"]["micro_f1"],
        "themes_micro_f1_ci_lo": _ci_lo("themes_micro_f1"),
        "themes_micro_f1_ci_hi": _ci_hi("themes_micro_f1"),
        "themes_macro_f1": ev["themes_multilabel"]["macro_f1"],
        "themes_mean_jaccard": ev["themes_multilabel"]["mean_sample_jaccard"],
        "Q2_macro_f1": ev["Q2_identity_track"]["macro_f1"],
        "Q2_macro_f1_ci_lo": _ci_lo("Q2_macro_f1"),
        "Q2_macro_f1_ci_hi": _ci_hi("Q2_macro_f1"),
        "Q2_unspecified_restraint": ev["Q2_identity_track"].get("unspecified_restraint_recall", ""),
        "Q3_macro_f1": ev["Q3_training_stage"]["macro_f1"],
        "Q4_macro_f1": ev["Q4_coping_orientation"]["macro_f1"],
        "Q4_macro_f1_ci_lo": _ci_lo("Q4_macro_f1"),
        "Q4_macro_f1_ci_hi": _ci_hi("Q4_macro_f1"),
        "Q5_5class_macro_f1": ev["Q5_affect_5class_v2_1"]["macro_f1"],
        "Q5_4class_macro_f1": ev["Q5_affect_4class_polarity"]["macro_f1"],
        "Q6_macro_f1": ev["Q6_comment_stance"]["macro_f1"],
        "Q6_4class_macro_f1": ev["Q6_collapsed_4class"]["macro_f1"],
        "Q6_4class_gwet_ac1": ev["Q6_collapsed_4class"]["gwet_ac1"],
        "has_irony_f1": ev["has_irony_flag"]["per_class"].get("1", {}).get("f1", ev["has_irony_flag"]["macro_f1"]),
        "composite_selection_score": ev["composite_selection_score"],
        "composite_ci_lo": _ci_lo("composite_selection_score"),
        "composite_ci_hi": _ci_hi("composite_selection_score"),
    }


def main() -> None:
    OUT_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    OUT_TBL_DIR.mkdir(parents=True, exist_ok=True)

    assert CODER1_SRC.is_file(), f"Missing verified human blind coder 1 file: {CODER1_SRC}"
    coder1_sha = hashlib.sha256(CODER1_SRC.read_bytes()).hexdigest()
    nw = load_norm_coder(CODER1_SRC)
    assert len(nw) == 480, f"Expected 480 records in CODER1, got {len(nw)}"

    units_raw = json.loads(UNITS_JSON.read_text(encoding="utf-8"))
    base_units = units_raw["units"] if isinstance(units_raw, dict) and "units" in units_raw else units_raw
    split_map: Dict[str, str] = {}
    with open(SPLIT_CSV, encoding="utf-8-sig") as f_sp:
        for row in csv.DictReader(f_sp):
            split_map[row["gold_unit_id"].strip()] = row["split"].strip()
    for u in base_units:
        u["split"] = split_map[u["unit_id"]]

    dual_mode = VERIFIED_C2_SRC.is_file() and VERIFIED_ADJ_SRC.is_file()
    if dual_mode:
        nl = load_norm_coder(VERIFIED_C2_SRC)
        nz = load_norm_coder(VERIFIED_ADJ_SRC)
        c2_sha = hashlib.sha256(VERIFIED_C2_SRC.read_bytes()).hexdigest()
        adj_sha = hashlib.sha256(VERIFIED_ADJ_SRC.read_bytes()).hexdigest()
        target_map = {uid: (nz[uid] if uid in nz else nw[uid]) for uid in nw}
    else:
        nl = {}
        c2_sha = ""
        adj_sha = ""
        target_map = nw

    gold_units_480 = to_gt_units(base_units, target_map)
    gold_lookup = {u["unit_id"]: u for u in gold_units_480}
    dev_units = [u for u in gold_units_480 if u["split"] == "DEV_160"]
    test_units = [u for u in gold_units_480 if u["split"] == "TEST_320_LOCKED"]

    prev_eval_path = OUT_EVAL_DIR / "gold_480_evaluation_summary.json"
    prev_eval = json.loads(prev_eval_path.read_text(encoding="utf-8")) if prev_eval_path.is_file() else {}
    s2_audit = prev_eval.get("s2_crisis_audit_41") or {}
    rob_audits = dict(prev_eval.get("robustness_audits") or {})

    ckpt_dir = BUNDLE_DIR / "outputs" / "checkpoints"
    model_specs = [
        ("M1_Strata_Qwen38FlashNext", "M1_Strata_Qwen38FlashNext_gold480.jsonl"),
        ("M2_Q8_nothink", "M2_Q8_nothink_gold480.jsonl"),
        ("M2_Q8_think", "M2_Q8_think_gold480.jsonl"),
        ("M2_UDQ6_nothink", "M2_UDQ6_nothink_gold480.jsonl"),
        ("M2_UDQ4_nothink", "M2_UDQ4_nothink_gold480.jsonl"),
        ("M2_IQ2XXS_nothink", "M2_IQ2XXS_nothink_gold480.jsonl"),
        ("M3_Gemma4_31B", "M3_Gemma4_31B_gold480.jsonl"),
        ("M4_Qwopus_27B", "M4_Qwopus_27B_gold480.jsonl"),
        ("M5_Huihui_Abliterated_27B", "M5_Huihui_Abliterated_27B_gold480.jsonl"),
        ("M6_GLM53_Flash_321B", "M6_GLM53_Flash_321B_gold480.jsonl"),
        ("M7_DeepSeek_V4_Flash", "M7_DeepSeek_V4_Flash_gold480.jsonl"),
        ("M8_Llama33_70B_Q8", "M8_Llama33_70B_Q8_gold480.jsonl"),
        ("M9_Qwen4_35B_A3B_Q8_nothink", "M9_Qwen4_35B_A3B_Q8_nothink_gold480.jsonl"),
        ("M9_Qwen4_35B_A3B_Q8_think", "M9_Qwen4_35B_A3B_Q8_think_gold480.jsonl"),
        ("M10_Qwen4_35B_A3B_Heretic_Q8", "M10_Qwen4_35B_A3B_Heretic_Q8_gold480.jsonl"),
        ("M11_Qwen4_35B_A3B_Uncensored_Q4", "M11_Qwen4_35B_A3B_Uncensored_Q4_gold480.jsonl"),
    ]

    models_out: Dict[str, Any] = {}
    flat_rows: List[Dict[str, Any]] = []

    if dual_mode:
        irr_test320 = compute_dual_human_irr([u for u in base_units if u["split"] == "TEST_320_LOCKED"], nw, nl)
        pm_h = irr_test320["pairwise_head_to_head_metrics"]
        flat_rows.append(
            {
                "model_run": "Dual_Clinician_Blind_IRR",
                "split": "TEST_320_LOCKED",
                "n_units": irr_test320["n_units"],
                "valid_schema_rate": 1.0,
                "Q1_accuracy": pm_h["Q1_accuracy"],
                "Q1_macro_f1": "",
                "Q1_cohen_kappa": pm_h["Q1_cohen_kappa"],
                "Q1_gwet_ac1": pm_h["Q1_gwet_ac1"],
                "Q1_gwet_ac1_ci_lo": "",
                "Q1_gwet_ac1_ci_hi": "",
                "exclusion_intercept_recall": pm_h["exclusion_intercept_recall"],
                "exclusion_intercept_ci_lo": "",
                "exclusion_intercept_ci_hi": "",
                "exclusion_exact_recall": "",
                "themes_micro_f1": pm_h["themes_micro_f1"],
                "themes_micro_f1_ci_lo": "",
                "themes_micro_f1_ci_hi": "",
                "themes_macro_f1": irr_test320["themes_multilabel"]["macro_f1"],
                "themes_mean_jaccard": irr_test320["themes_multilabel"]["mean_jaccard"],
                "Q2_macro_f1": pm_h["Q2_macro_f1"],
                "Q2_macro_f1_ci_lo": "",
                "Q2_macro_f1_ci_hi": "",
                "Q2_unspecified_restraint": "",
                "Q3_macro_f1": "",
                "Q4_macro_f1": pm_h["Q4_macro_f1"],
                "Q4_macro_f1_ci_lo": "",
                "Q4_macro_f1_ci_hi": "",
                "Q5_5class_macro_f1": "",
                "Q5_4class_macro_f1": "",
                "Q6_macro_f1": "",
                "Q6_4class_macro_f1": "",
                "Q6_4class_gwet_ac1": irr_test320["Q6_collapsed_4class"]["gwet_ac1"],
                "has_irony_f1": "",
                "composite_selection_score": pm_h["composite_selection_score"],
                "composite_ci_lo": "",
                "composite_ci_hi": "",
            }
        )

    for mk, fn in model_specs:
        p = ckpt_dir / fn
        if not p.is_file():
            continue
        pm = load_predictions_file(p, gold_lookup)
        ev_dev = evaluate_subset(dev_units, pm)
        ev_test = evaluate_subset(test_units, pm)
        ev_all = evaluate_subset(gold_units_480, pm)
        bci_test = bootstrap_subset_95ci(test_units, pm, n_boot=1000, seed=20261205)

        models_out[mk] = {
            "prediction_file": fn,
            "splits": {
                "DEV_160": ev_dev,
                "TEST_320_LOCKED": ev_test,
                "ALL_480": ev_all,
            },
            "test320_bootstrap_95ci": bci_test,
        }
        flat_rows.append(make_flat_row(mk, "DEV_160", ev_dev, None))
        flat_rows.append(make_flat_row(mk, "TEST_320_LOCKED", ev_test, bci_test))
        flat_rows.append(make_flat_row(mk, "ALL_480", ev_all, None))

    pt_prev = rob_audits.get("prompt_perturbation_flip_audit_test320") or {}
    for mk_pt, pt_fn in [
        ("M2_Q8_think", "M2_Q8_think_test320_reversed_opts.jsonl"),
        ("M3_Gemma4_31B", "M3_Gemma4_31B_test320_reversed_opts.jsonl"),
    ]:
        p_rev = ckpt_dir / pt_fn
        if p_rev.is_file() and mk_pt in models_out:
            pm_rev = load_predictions_file(p_rev, gold_lookup)
            ev_rev = evaluate_subset(test_units, pm_rev)
            base_comp = models_out[mk_pt]["splits"]["TEST_320_LOCKED"]["composite_selection_score"]
            if mk_pt in pt_prev:
                pt_prev[mk_pt]["reversed_composite"] = ev_rev["composite_selection_score"]
                pt_prev[mk_pt]["composite_delta"] = round(ev_rev["composite_selection_score"] - base_comp, 4)

    best_mk = max(models_out.keys(), key=lambda k: models_out[k]["splits"]["TEST_320_LOCKED"]["composite_selection_score"])

    ref_meta: Dict[str, Any] = {
        "mode": "dual_clinician_adjudicated" if dual_mode else "single_clinician_verified_awaiting_c2",
        "designation": (
            "Dual-Clinician Blind-Annotated, Third-Physician Adjudicated Reference Standard"
            if dual_mode
            else "Physician-Verified Blind Reference Benchmark (YW, n=480; 2nd blind clinician test320 in progress)"
        ),
        "codebook_version": "v2.1_final_20261202",
        "n_total": 480,
        "n_dev": 160,
        "n_test_locked": 320,
        "blind_coder_1": {
            "initials": "YW",
            "name": "Blind Resident Coder 1",
            "clinical_role": "Social-recruit standardized residency trainee",
            "sha256": coder1_sha,
            "anchor_probes": "15/15 (100.0%)",
            "unfounded_track_guesses": "0/5 (0.0%)",
        },
    }
    if dual_mode:
        ref_meta["blind_coder_2_sha256"] = c2_sha
        ref_meta["adjudicator_sha256"] = adj_sha
        ref_meta["dual_clinician_blind_irr_test320"] = irr_test320

    summary_out = {
        "reference_metadata": ref_meta,
        "champion_on_TEST_320_LOCKED": {
            "model_run": best_mk,
            "composite_selection_score": models_out[best_mk]["splits"]["TEST_320_LOCKED"]["composite_selection_score"],
        },
        "models": models_out,
        "s2_crisis_audit_41": s2_audit,
        "robustness_audits": rob_audits,
    }

    (OUT_EVAL_DIR / "gold_480_evaluation_summary.json").write_text(json.dumps(summary_out, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_TBL_DIR / "pure_human_irr_and_benchmark_summary.json").write_text(json.dumps(ref_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = OUT_EVAL_DIR / "gold_480_leaderboard_flat.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat_rows[0].keys()))
        w.writeheader()
        w.writerows(flat_rows)

    print(f"[OK] Gold_480 evaluation ({ref_meta['mode']}) completed across {len(models_out)} LLM runs! Best on TEST_320: {best_mk} ({models_out[best_mk]['splits']['TEST_320_LOCKED']['composite_selection_score']:.4f})")


if __name__ == "__main__":
    main()
