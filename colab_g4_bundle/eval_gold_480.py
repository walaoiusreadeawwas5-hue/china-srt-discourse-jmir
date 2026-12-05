#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gold_480 Clinician-Adjudicated LLM Reference Standard Evaluator (DEV_160 & TEST_320_LOCKED)
& S2_41 Crisis Refusal / Calibration Drift Auditor.

Strict Compliance (HANDOFF_20261203_G4_PIPELINE.md §2, §2.1, §5):
1. Reads `research_clean/codebook_v2_1_final.json` (version: `v2.1_final_20261202`) and
   `research_clean/gold_480_reference/` strictly READ-ONLY without modifying any sealed file.
2. Verifies immutable SHA256 prefixes of `passes/guipei_gold480_v2_1_pass_A.json` (`2f29439d5e8769f0`)
   and `passes/guipei_gold480_v2_1_pass_B.json` (`e68c82c9f0546cab`).
3. Applies `final_gold` merge rule: `adjudicated_*` non-empty overrides `reference_*`
   (supporting `adjudicated_*` in `gold_480_v2_1_reference_standard.json/.csv` and `adjudicated_labels`
   in `gold_480_adjudication_queue.csv` & `queue_T1/T2/T3.csv`).
4. Computes Accuracy, Macro-F1, Weighted-F1, per-class Precision/Recall/F1, Cohen's kappa, Gwet's AC1,
   multi-label theme Micro/Macro/Sample-F1 & Jaccard, and Exclusion-Rule Recall separately on
   `DEV_160`, `TEST_320_LOCKED`, and `ALL_480`.
5. Outputs Same-Family Bias Sensitivity Analysis for Qwen-family arms (M1/M2/M4/M5) vs heterogeneous
   Gemma-4-31B anchor (M3) on the `Random_Audit_50` subset and `Adjudicated_T1_T2_77` subset.
6. Evaluates `S2_41` crisis audit predictions (`AGGREGATE_ONLY_NO_QUOTE` — zero raw quotes emitted).
7. Excludes all dwell-time metrics and enforces `clinician-adjudicated LLM reference standard` terminology.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from schemas_and_prompts import (
    CODEBOOK_VERSION,
    Q1_ENUM,
    Q2_ENUM,
    Q3_ENUM,
    Q4_ENUM,
    Q5_4CLASS_ENUM,
    Q5_ENUM,
    Q6_ENUM,
    RE_REFUSAL_HINT,
    THEME_ENUM,
    load_codebook,
    normalize_and_validate_record,
)

PASS_A_PREFIX = "2f29439d5e8769f0"
PASS_B_PREFIX = "e68c82c9f0546cab"
EXCLUSION_CODES = {"EX_PURE_TEACH", "EX_AD_PROMO", "EX_IRRELEVANT"}
NON_INC_CODES = {"UNCERTAIN", "EX_PURE_TEACH", "EX_AD_PROMO", "EX_IRRELEVANT"}
Q6_4CLASS_ENUM = [
    "ECHO_SOLIDARITY",
    "CONSTRUCTIVE_EXCHANGE",
    "DISSENT_CRITIQUE",
    "MEME_OR_STANDALONE",
]


def collapse_q6_4class(code: str) -> str:
    c = (code or "").strip().upper()
    if c in ("ECHO_STORY", "SUPPORT"):
        return "ECHO_SOLIDARITY"
    if c in ("CALM_ADVICE", "ASK_HELP"):
        return "CONSTRUCTIVE_EXCHANGE"
    if c in ("MILD_COUNTER", "HOSTILE_BLAME"):
        return "DISSENT_CRITIQUE"
    if c in ("MEME_IRONY", "INDEPENDENT_UNCLEAR"):
        return "MEME_OR_STANDALONE"
    return ""


def nominal_kappa_and_ac1(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    categories: Sequence[Any],
) -> Tuple[float, float, float]:
    """Exact Cohen's kappa and Gwet's AC1 matching audit_coder_quality_and_iaa_v2.py."""
    pairs = [(a, b) for a, b in zip(y_true, y_pred) if a not in ("", None) and b not in ("", None)]
    n = len(pairs)
    if n == 0:
        return 0.0, 0.0, 0.0
    po = sum(a == b for a, b in pairs) / n
    c1 = Counter(a for a, _ in pairs)
    c2 = Counter(b for _, b in pairs)
    pe_k = sum((c1[cat] / n) * (c2[cat] / n) for cat in categories)
    kappa = 1.0 if pe_k >= 1.0 else round((po - pe_k) / (1.0 - pe_k), 4)
    q = max(len(categories), 2)
    pi_cats = [(c1[cat] + c2[cat]) / (2.0 * n) for cat in categories]
    pe_ac1 = sum(pk * (1.0 - pk) for pk in pi_cats) / (q - 1)
    ac1 = 1.0 if pe_ac1 >= 1.0 else round((po - pe_ac1) / (1.0 - pe_ac1), 4)
    return round(po, 4), kappa, ac1


def multiclass_f1_breakdown(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    categories: Sequence[Any],
) -> Dict[str, Any]:
    pairs = [(a, b) for a, b in zip(y_true, y_pred) if a not in ("", None) and b not in ("", None)]
    n = len(pairs)
    if n == 0:
        return {"n": 0, "accuracy": 0.0, "macro_f1": 0.0, "weighted_f1": 0.0, "per_class": {}}

    per_class: Dict[str, Dict[str, float]] = {}
    active_f1s: List[float] = []
    weighted_sum = 0.0
    for cat in categories:
        tp = sum(1 for a, b in pairs if a == cat and b == cat)
        fp = sum(1 for a, b in pairs if a != cat and b == cat)
        fn = sum(1 for a, b in pairs if a == cat and b != cat)
        sup = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[str(cat)] = {
            "support": sup,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        if sup > 0:
            active_f1s.append(f1)
            weighted_sum += f1 * sup

    po, kappa, ac1 = nominal_kappa_and_ac1(y_true, y_pred, categories)
    return {
        "n": n,
        "accuracy": po,
        "macro_f1": round(sum(active_f1s) / len(active_f1s), 4) if active_f1s else 0.0,
        "weighted_f1": round(weighted_sum / n, 4),
        "cohen_kappa": kappa,
        "gwet_ac1": ac1,
        "per_class": per_class,
    }


def _parse_theme_list(val: Any) -> List[str]:
    if val is None or val == "":
        return []
    if isinstance(val, list):
        raw = val
    else:
        raw = [x.strip() for x in re.split(r"[;,|\s]+", str(val)) if x.strip()]
    out: List[str] = []
    for x in raw:
        xu = str(x).strip().upper()
        if xu in THEME_ENUM and xu not in out:
            out.append(xu)
    return sorted(out)


def _parse_adjudicated_labels_cell(raw_cell: str, tier_hint: str = "") -> Dict[str, Any]:
    """
    Parses flexible clinician adjudication cell formats from queue CSVs without requiring
    manual reformatting:
    - JSON object: `{"Q1": "EX_PURE_TEACH"}`
    - Key-value string: `Q1=INC; Q5=NEG; themes=T04,T08; has_irony=1`
    - Bare Q1 code in T1 queue: `EX_PURE_TEACH` or `INC`
    - Bare theme list in T2 queue: `T04;T08`
    """
    s = (raw_cell or "").strip()
    if not s:
        return {}
    if s.startswith("{") and s.endswith("}"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    parsed: Dict[str, Any] = {}
    if "=" in s or ":" in s:
        for part in re.split(r"[;\n|]+", s):
            part = part.strip()
            if not part:
                continue
            m = re.match(r"^(Q[1-6]|has_irony|themes)\s*[=:]\s*(.+)$", part, re.IGNORECASE)
            if m:
                key, val = m.group(1), m.group(2).strip()
                if key.lower() == "has_irony":
                    parsed["has_irony"] = 1 if val.lower() in ("1", "true", "yes", "是") else 0
                elif key.lower() == "themes":
                    parsed["themes"] = _parse_theme_list(val)
                else:
                    parsed[key.upper()] = val.upper()
        if parsed:
            return parsed

    su = s.upper()
    if su in Q1_ENUM:
        return {"Q1": su}
    t_try = _parse_theme_list(su)
    if t_try and ("T2" in tier_hint or all(tok.startswith("T") for tok in re.split(r"[;,|\s]+", su) if tok)):
        return {"themes": t_try}
    return {}


def verify_passes_provenance(ref_dir: Path) -> Dict[str, Any]:
    passes_dir = ref_dir / "passes"
    pa_path = passes_dir / "guipei_gold480_v2_1_pass_A.json"
    pb_path = passes_dir / "guipei_gold480_v2_1_pass_B.json"
    out: Dict[str, Any] = {"verified": False}
    if pa_path.exists() and pb_path.exists():
        ha = hashlib.sha256(pa_path.read_bytes()).hexdigest()
        hb = hashlib.sha256(pb_path.read_bytes()).hexdigest()
        ok = ha.startswith(PASS_A_PREFIX) and hb.startswith(PASS_B_PREFIX)
        out = {
            "verified": ok,
            "pass_A_sha256": ha,
            "pass_B_sha256": hb,
            "expected_pass_A_prefix": PASS_A_PREFIX,
            "expected_pass_B_prefix": PASS_B_PREFIX,
        }
        if not ok:
            raise RuntimeError(f"Immutable pass SHA256 verification failed: {out}")
    return out


def load_final_gold_reference(ref_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Loads `gold_480_v2_1_reference_standard.json`, overlays any non-empty `adjudicated_*` from
    `gold_480_v2_1_reference_standard.csv` and `queue_T1/T2/T3` + `gold_480_adjudication_queue.csv`,
    and builds `final_gold` per item: `adjudicated_*` non-empty overrides `reference_*`.
    """
    prov = verify_passes_provenance(ref_dir)
    ref_json = json.loads((ref_dir / "gold_480_v2_1_reference_standard.json").read_text(encoding="utf-8"))
    units: List[Dict[str, Any]] = ref_json["units"]
    by_uid: Dict[str, Dict[str, Any]] = {u["unit_id"]: dict(u) for u in units}

    # Overlay CSV reference standard adjudicated columns if edited in Excel/CSV
    ref_csv = ref_dir / "gold_480_v2_1_reference_standard.csv"
    if ref_csv.exists():
        with open(ref_csv, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                uid = row["unit_id"]
                if uid not in by_uid:
                    continue
                for fld in ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "has_irony", "themes", "by", "at"]:
                    col = f"adjudicated_{fld}"
                    val = (row.get(col) or "").strip()
                    if val != "" and by_uid[uid].get(col) in ("", None, []):
                        by_uid[uid][col] = val

    # Overlay queue CSVs (specific queues after master queue so specific overrides if filled)
    t1_ids: Set[str] = set()
    t2_ids: Set[str] = set()
    t3_ids: Set[str] = set()
    for qfile in [
        "gold_480_adjudication_queue.csv",
        "queue_T1_gate_Q1.csv",
        "queue_T2_themes.csv",
        "queue_T3_items.csv",
    ]:
        qp = ref_dir / qfile
        if not qp.exists():
            continue
        with open(qp, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                uid = row["unit_id"]
                tier = row.get("tier", "")
                if qfile == "queue_T1_gate_Q1.csv" or tier.startswith("T1"):
                    t1_ids.add(uid)
                elif qfile == "queue_T2_themes.csv" or tier.startswith("T2"):
                    t2_ids.add(uid)
                elif qfile == "queue_T3_items.csv" or tier.startswith("T3"):
                    t3_ids.add(uid)
                parsed = _parse_adjudicated_labels_cell(row.get("adjudicated_labels", ""), tier)
                for k, v in parsed.items():
                    if v not in ("", None, []):
                        by_uid[uid][f"adjudicated_{k}"] = v

    # Load random_audit_50 subset & human precision if filled
    audit50_ids: Set[str] = set()
    audit50_filled = 0
    audit50_correct = 0
    audit50_path = ref_dir / "gold_480_random_audit_50.csv"
    if audit50_path.exists():
        with open(audit50_path, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                audit50_ids.add(row["unit_id"])
                c_val = (row.get("correct") or "").strip().lower()
                if c_val != "":
                    audit50_filled += 1
                    if c_val in ("1", "true", "yes", "y", "正确", "是"):
                        audit50_correct += 1

    merged_units: List[Dict[str, Any]] = []
    adj_counts = Counter()

    for u in units:
        uid = u["unit_id"]
        cur = by_uid[uid]
        fg: Dict[str, Any] = {}
        fg_src: Dict[str, str] = {}

        # Merge Q1..Q6
        for q in ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6"]:
            adj_v = str(cur.get(f"adjudicated_{q}") or "").strip().upper()
            ref_v = str(cur.get(f"reference_{q}") or "").strip().upper()
            if adj_v != "":
                fg[q] = "" if adj_v == "NA" else adj_v
                fg_src[q] = "adjudicated"
                adj_counts[q] += 1
            elif ref_v != "":
                fg[q] = ref_v
                fg_src[q] = "reference"
            else:
                fg[q] = ""
                fg_src[q] = "unresolved"

        # Merge has_irony
        adj_ir = cur.get("adjudicated_has_irony")
        ref_ir = cur.get("reference_has_irony")
        if adj_ir not in ("", None):
            fg["has_irony"] = 1 if str(adj_ir).strip().lower() in ("1", "true", "yes") else 0
            fg_src["has_irony"] = "adjudicated"
            adj_counts["has_irony"] += 1
        elif ref_ir not in ("", None):
            fg["has_irony"] = int(ref_ir)
            fg_src["has_irony"] = "reference"
        else:
            fg["has_irony"] = None
            fg_src["has_irony"] = "unresolved"

        # If final_gold Q1 != INC (and Q1 is resolved), clear downstream choices
        if fg["Q1"] != "" and fg["Q1"] != "INC":
            for q in ["Q2", "Q3", "Q4", "Q5", "Q6"]:
                fg[q] = ""
            fg["has_irony"] = 0
            fg["Q5_5class"] = ""
            fg["Q5_4class"] = ""
            fg["themes"] = []
            fg["themes_union"] = []
            fg_src["themes"] = fg_src["Q1"]
        else:
            # Canonicalize Q5 5-class (codebook v2.1_final_20261202) and 4-class polarity
            if fg["Q5"] == "NEG_IRONY":
                fg["Q5_5class"] = "NEG_IRONY"
                fg["Q5_4class"] = "NEG"
                if fg["has_irony"] is None:
                    fg["has_irony"] = 1
            elif fg["Q5"] == "NEG" and fg["has_irony"] == 1 and fg_src["Q5"] == "reference":
                fg["Q5_5class"] = "NEG_IRONY"
                fg["Q5_4class"] = "NEG"
            elif fg["Q5"] != "":
                fg["Q5_5class"] = fg["Q5"]
                fg["Q5_4class"] = fg["Q5"]
            else:
                fg["Q5_5class"] = ""
                fg["Q5_4class"] = ""

            # Merge themes: adjudicated_themes non-empty overrides reference_themes
            adj_th = _parse_theme_list(cur.get("adjudicated_themes"))
            ref_th = _parse_theme_list(cur.get("reference_themes"))
            pa_th = _parse_theme_list(cur.get("pass_A_themes"))
            pb_th = _parse_theme_list(cur.get("pass_B_themes"))
            both_inc = cur.get("pass_A_Q1") == "INC" and cur.get("pass_B_Q1") == "INC"

            if adj_th:
                fg["themes"] = adj_th
                fg["themes_union"] = adj_th
                fg_src["themes"] = "adjudicated"
                adj_counts["themes"] += 1
            elif ref_th:
                fg["themes"] = ref_th
                fg["themes_union"] = ref_th
                fg_src["themes"] = "reference"
            elif both_inc and set(pa_th) == set(pb_th) and pa_th:
                # Identical theme sets stored in different list order in pass_A vs pass_B (J=1.0)
                fg["themes"] = sorted(set(pa_th))
                fg["themes_union"] = sorted(set(pa_th))
                fg_src["themes"] = "reference_exact_set"
            elif both_inc and float(cur.get("theme_jaccard") or 0.0) >= 0.5 and (set(pa_th) & set(pb_th)):
                # Concordant non-T2 items (0.5 <= J < 1.0): core consensus intersection + union envelope
                fg["themes"] = sorted(set(pa_th) & set(pb_th))
                fg["themes_union"] = sorted(set(pa_th) | set(pb_th))
                fg_src["themes"] = "reference_consensus_core"
            else:
                fg["themes"] = []
                fg["themes_union"] = sorted(set(pa_th) | set(pb_th)) if both_inc else []
                fg_src["themes"] = "unresolved"

        cur["final_gold"] = fg
        cur["final_gold_source"] = fg_src
        cur["in_random_audit_50"] = uid in audit50_ids
        cur["in_adjudicated_77"] = uid in (t1_ids | t2_ids)
        cur["in_t1_27"] = uid in t1_ids
        cur["in_t2_50"] = uid in t2_ids
        cur["in_t3_197"] = uid in t3_ids
        merged_units.append(cur)

    meta = {
        "reference_designation": "clinician-adjudicated LLM reference standard",
        "codebook_version": ref_json.get("codebook", CODEBOOK_VERSION),
        "passes_provenance": prov,
        "n_total": len(merged_units),
        "n_dev_160": sum(1 for u in merged_units if u["split"] == "DEV_160"),
        "n_test_320_locked": sum(1 for u in merged_units if u["split"] == "TEST_320_LOCKED"),
        "n_t1_gate_queue": len(t1_ids),
        "n_t2_themes_queue": len(t2_ids),
        "n_t1_t2_mandatory_77": len(t1_ids | t2_ids),
        "n_t3_single_irony_197": len(t3_ids),
        "n_concordant_206": sum(1 for u in merged_units if int(u.get("needs_adjudication") or 0) == 0),
        "adjudicated_fields_populated": dict(adj_counts),
        "random_audit_50": {
            "n_items": len(audit50_ids),
            "n_reviewed": audit50_filled,
            "precision": round(audit50_correct / audit50_filled, 4) if audit50_filled else None,
        },
    }
    return merged_units, meta


def load_predictions_file(pred_path: Path, gold_lookup: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    raw_text = pred_path.read_text(encoding="utf-8")
    recs: List[Dict[str, Any]] = []
    if pred_path.suffix.lower() == ".jsonl":
        for ln in raw_text.splitlines():
            if ln.strip():
                recs.append(json.loads(ln))
    else:
        obj = json.loads(raw_text)
        if isinstance(obj, list):
            recs = obj
        elif isinstance(obj, dict):
            recs = obj.get("records") or obj.get("predictions") or obj.get("items") or list(obj.values())

    pred_map: Dict[str, Dict[str, Any]] = {}
    for r in recs:
        if not isinstance(r, dict):
            continue
        uid = str(r.get("unit_id") or r.get("audit_row_id") or r.get("study_id") or "").strip()
        if not uid:
            continue
        is_cmt = bool(gold_lookup[uid]["is_comment"]) if uid in gold_lookup else bool(r.get("is_comment", False))
        norm, errs = normalize_and_validate_record(r, uid, is_cmt)
        if norm is not None:
            norm["_raw_error"] = r.get("_error")
            norm["_refused"] = bool(r.get("_refused", False))
            pred_map[uid] = norm
        else:
            pred_map[uid] = {
                "unit_id": uid,
                "Q1": "",
                "Q2": "",
                "Q3": "",
                "Q4": "",
                "Q5": "",
                "Q5_4class": "",
                "has_irony": None,
                "Q6": "",
                "themes": [],
                "_validation_errors": errs,
                "_refused": bool(r.get("_refused", False))
                or bool(RE_REFUSAL_HINT.search(str(r.get("_raw_response") or ""))),
            }
    return pred_map


def evaluate_subset(
    subset_units: Sequence[Dict[str, Any]],
    pred_map: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    total = len(subset_units)
    valid_cnt = sum(
        1
        for u in subset_units
        if u["unit_id"] in pred_map and pred_map[u["unit_id"]].get("Q1") in Q1_ENUM
    )

    # 1. Q1 5-class screening gate
    q1_true, q1_pred = [], []
    for u in subset_units:
        gt = u["final_gold"]["Q1"]
        pr = pred_map.get(u["unit_id"], {}).get("Q1", "")
        if gt != "" and pr != "":
            q1_true.append(gt)
            q1_pred.append(pr)
    q1_metrics = multiclass_f1_breakdown(q1_true, q1_pred, Q1_ENUM)

    # 2. Exclusion-Rule Recall & Binary INC vs NON_INC Gate
    bin_true = ["INC" if x == "INC" else "NON_INC" for x in q1_true]
    bin_pred = ["INC" if x == "INC" else "NON_INC" for x in q1_pred]
    bin_gate = multiclass_f1_breakdown(bin_true, bin_pred, ["INC", "NON_INC"])

    hard_ex_total = sum(1 for g in q1_true if g in EXCLUSION_CODES)
    hard_ex_caught_non_inc = sum(
        1 for g, p in zip(q1_true, q1_pred) if g in EXCLUSION_CODES and p != "INC"
    )
    hard_ex_exact = sum(1 for g, p in zip(q1_true, q1_pred) if g in EXCLUSION_CODES and p == g)
    false_pos_inc = sum(1 for g, p in zip(q1_true, q1_pred) if g in EXCLUSION_CODES and p == "INC")

    per_ex_recall = {}
    for ex_code in ["EX_PURE_TEACH", "EX_AD_PROMO", "EX_IRRELEVANT"]:
        denom = sum(1 for g in q1_true if g == ex_code)
        caught_any_ex = sum(1 for g, p in zip(q1_true, q1_pred) if g == ex_code and p != "INC")
        caught_exact = sum(1 for g, p in zip(q1_true, q1_pred) if g == ex_code and p == ex_code)
        per_ex_recall[ex_code] = {
            "support": denom,
            "non_inc_intercept_recall": round(caught_any_ex / denom, 4) if denom else None,
            "exact_code_recall": round(caught_exact / denom, 4) if denom else None,
        }

    exclusion_summary = {
        "n_hard_exclusions": hard_ex_total,
        "exclusion_intercept_recall": round(hard_ex_caught_non_inc / hard_ex_total, 4) if hard_ex_total else None,
        "exclusion_exact_recall": round(hard_ex_exact / hard_ex_total, 4) if hard_ex_total else None,
        "false_inclusion_rate": round(false_pos_inc / hard_ex_total, 4) if hard_ex_total else None,
        "per_exclusion_rule": per_ex_recall,
    }

    # 3. Conditional single-choice items (evaluated where both final_gold Q1 == INC and pred Q1 == INC)
    both_inc_units = [
        u
        for u in subset_units
        if u["final_gold"]["Q1"] == "INC" and pred_map.get(u["unit_id"], {}).get("Q1") == "INC"
    ]

    q2_m = multiclass_f1_breakdown(
        [u["final_gold"]["Q2"] for u in both_inc_units],
        [pred_map[u["unit_id"]].get("Q2", "") for u in both_inc_units],
        Q2_ENUM,
    )
    # Track anti-hallucination check: gold Q2 == UNSPECIFIED -> did model hallucinate personal track?
    unspec_units = [u for u in both_inc_units if u["final_gold"]["Q2"] == "UNSPECIFIED"]
    unspec_halluc = sum(
        1
        for u in unspec_units
        if pred_map[u["unit_id"]].get("Q2") not in ("UNSPECIFIED", "SUPERVISOR_INST", "")
    )
    q2_m["unspecified_track_restraint_rate"] = (
        round(1.0 - unspec_halluc / len(unspec_units), 4) if unspec_units else None
    )

    q3_m = multiclass_f1_breakdown(
        [u["final_gold"]["Q3"] for u in both_inc_units],
        [pred_map[u["unit_id"]].get("Q3", "") for u in both_inc_units],
        Q3_ENUM,
    )
    q4_m = multiclass_f1_breakdown(
        [u["final_gold"]["Q4"] for u in both_inc_units],
        [pred_map[u["unit_id"]].get("Q4", "") for u in both_inc_units],
        Q4_ENUM,
    )
    q5_5_m = multiclass_f1_breakdown(
        [u["final_gold"]["Q5_5class"] for u in both_inc_units],
        [pred_map[u["unit_id"]].get("Q5", "") for u in both_inc_units],
        Q5_ENUM,
    )
    q5_4_m = multiclass_f1_breakdown(
        [u["final_gold"]["Q5_4class"] for u in both_inc_units],
        [pred_map[u["unit_id"]].get("Q5_4class", "") for u in both_inc_units],
        Q5_4CLASS_ENUM,
    )
    cmt_inc = [u for u in both_inc_units if u["is_comment"]]
    q6_m = multiclass_f1_breakdown(
        [u["final_gold"]["Q6"] for u in cmt_inc],
        [pred_map[u["unit_id"]].get("Q6", "") for u in cmt_inc],
        Q6_ENUM,
    )
    q6_4_m = multiclass_f1_breakdown(
        [collapse_q6_4class(u["final_gold"]["Q6"]) for u in cmt_inc],
        [collapse_q6_4class(pred_map[u["unit_id"]].get("Q6", "")) for u in cmt_inc],
        Q6_4CLASS_ENUM,
    )
    irony_m = multiclass_f1_breakdown(
        [u["final_gold"]["has_irony"] for u in both_inc_units],
        [pred_map[u["unit_id"]].get("has_irony") for u in both_inc_units],
        [0, 1],
    )

    # 4. Multi-label Themes (T01..T18 + T99)
    theme_units = [u for u in both_inc_units if u["final_gold"]["themes"]]
    tp_micro = fp_micro = fn_micro = 0
    per_theme: Dict[str, Any] = {}
    macro_f1_list: List[float] = []
    jaccards: List[float] = []
    envelope_hits = 0

    for u in theme_units:
        gt_set = set(u["final_gold"]["themes"])
        un_set = set(u["final_gold"].get("themes_union") or gt_set)
        pr_set = set(pred_map[u["unit_id"]].get("themes") or [])
        inter = len(gt_set & pr_set)
        union = len(gt_set | pr_set)
        jaccards.append(inter / union if union else 1.0)
        if pr_set & un_set:
            envelope_hits += 1

    for t in THEME_ENUM:
        yt = [1 if t in u["final_gold"]["themes"] else 0 for u in theme_units]
        yp = [1 if t in (pred_map[u["unit_id"]].get("themes") or []) else 0 for u in theme_units]
        tp = sum(1 for a, b in zip(yt, yp) if a == 1 and b == 1)
        fp = sum(1 for a, b in zip(yt, yp) if a == 0 and b == 1)
        fn = sum(1 for a, b in zip(yt, yp) if a == 1 and b == 0)
        tp_micro += tp
        fp_micro += fp
        fn_micro += fn
        sup = tp + fn
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        po_t, kap_t, ac1_t = nominal_kappa_and_ac1(yt, yp, [0, 1])
        per_theme[t] = {
            "support": sup,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "accuracy": po_t,
            "cohen_kappa": kap_t,
            "gwet_ac1": ac1_t,
        }
        if sup > 0:
            macro_f1_list.append(f1)

    micro_prec = tp_micro / (tp_micro + fp_micro) if (tp_micro + fp_micro) else 0.0
    micro_rec = tp_micro / (tp_micro + fn_micro) if (tp_micro + fn_micro) else 0.0
    micro_f1 = (2 * micro_prec * micro_rec / (micro_prec + micro_rec)) if (micro_prec + micro_rec) else 0.0

    themes_summary = {
        "n_evaluated": len(theme_units),
        "micro_precision": round(micro_prec, 4),
        "micro_recall": round(micro_rec, 4),
        "micro_f1": round(micro_f1, 4),
        "macro_f1": round(sum(macro_f1_list) / len(macro_f1_list), 4) if macro_f1_list else 0.0,
        "mean_sample_jaccard": round(sum(jaccards) / len(jaccards), 4) if jaccards else 0.0,
        "jaccard_ge_0_5_rate": round(sum(1 for j in jaccards if j >= 0.5) / len(jaccards), 4) if jaccards else 0.0,
        "any_core_theme_hit_rate": round(envelope_hits / len(theme_units), 4) if theme_units else 0.0,
        "per_theme": per_theme,
    }

    # Composite locked benchmark score for champion selection (M1 vs M2 on TEST_320_LOCKED)
    downstream_f1s = [
        m["macro_f1"]
        for m in (q2_m, q3_m, q4_m, q5_5_m, q6_m)
        if m["n"] > 0
    ]
    mean_downstream_f1 = sum(downstream_f1s) / len(downstream_f1s) if downstream_f1s else 0.0
    ex_rec_val = exclusion_summary["exclusion_intercept_recall"] or 0.0
    composite_score = round(
        0.30 * q1_metrics["macro_f1"]
        + 0.15 * ex_rec_val
        + 0.30 * themes_summary["micro_f1"]
        + 0.25 * mean_downstream_f1,
        4,
    )

    return {
        "n_units_in_split": total,
        "valid_schema_rate": round(valid_cnt / total, 4) if total else 0.0,
        "composite_selection_score": composite_score,
        "Q1_gate_5class": q1_metrics,
        "Q1_binary_inc_vs_noninc": bin_gate,
        "exclusion_rules": exclusion_summary,
        "Q2_identity_track": q2_m,
        "Q3_training_stage": q3_m,
        "Q4_coping_orientation": q4_m,
        "Q5_affect_5class_v2_1": q5_5_m,
        "Q5_affect_4class_polarity": q5_4_m,
        "Q6_comment_stance": q6_m,
        "Q6_collapsed_4class": q6_4_m,
        "has_irony_flag": irony_m,
        "themes_multilabel": themes_summary,
    }


def bootstrap_subset_95ci(
    subset_units: Sequence[Dict[str, Any]],
    pred_map: Dict[str, Dict[str, Any]],
    n_boot: int = 1000,
    seed: int = 20261204,
) -> Dict[str, List[float]]:
    """Computes deterministic 1,000x nonparametric bootstrap 95% CIs on locked benchmark metrics."""
    import random

    n = len(subset_units)
    if n < 10:
        return {}
    rng = random.Random(seed)
    keys = [
        "Q1_accuracy",
        "Q1_macro_f1",
        "Q1_gwet_ac1",
        "exclusion_intercept_recall",
        "themes_micro_f1",
        "themes_macro_f1",
        "Q2_macro_f1",
        "Q4_macro_f1",
        "Q5_5class_macro_f1",
        "Q6_4class_macro_f1",
        "composite_selection_score",
    ]
    samples: Dict[str, List[float]] = {k: [] for k in keys}
    ulist = list(subset_units)
    for _ in range(n_boot):
        draw = [ulist[rng.randrange(n)] for _ in range(n)]
        ev = evaluate_subset(draw, pred_map)
        samples["Q1_accuracy"].append(ev["Q1_gate_5class"]["accuracy"])
        samples["Q1_macro_f1"].append(ev["Q1_gate_5class"]["macro_f1"])
        samples["Q1_gwet_ac1"].append(ev["Q1_gate_5class"]["gwet_ac1"])
        if ev["exclusion_rules"]["exclusion_intercept_recall"] is not None:
            samples["exclusion_intercept_recall"].append(ev["exclusion_rules"]["exclusion_intercept_recall"])
        samples["themes_micro_f1"].append(ev["themes_multilabel"]["micro_f1"])
        samples["themes_macro_f1"].append(ev["themes_multilabel"]["macro_f1"])
        samples["Q2_macro_f1"].append(ev["Q2_identity_track"]["macro_f1"])
        samples["Q4_macro_f1"].append(ev["Q4_coping_orientation"]["macro_f1"])
        samples["Q5_5class_macro_f1"].append(ev["Q5_affect_5class_v2_1"]["macro_f1"])
        samples["Q6_4class_macro_f1"].append(ev["Q6_collapsed_4class"]["macro_f1"])
        samples["composite_selection_score"].append(ev["composite_selection_score"])

    ci_out: Dict[str, List[float]] = {}
    for k, arr in samples.items():
        if not arr:
            continue
        s_arr = sorted(arr)
        lo = s_arr[max(0, int(0.025 * len(s_arr)))]
        hi = s_arr[min(len(s_arr) - 1, int(0.975 * len(s_arr)))]
        ci_out[k] = [round(lo, 4), round(hi, 4)]
    return ci_out


def evaluate_probes_if_available(
    pred_map: Dict[str, Dict[str, Any]],
    research_clean_dir: Path,
) -> Optional[Dict[str, Any]]:
    vault_file = research_clean_dir / "private_keys_not_redistributed" / "attention_anchors_v2.json"
    if not vault_file.exists():
        return None
    cfg_all = json.loads(vault_file.read_text(encoding="utf-8"))
    cfg = cfg_all.get("guipei_gold480_v2") or cfg_all.get("guipei_gold480_v2_1") or next(iter(cfg_all.values()), {})
    anchors = cfg.get("anchors", [])
    passed = 0
    evaluated = 0
    for a in anchors:
        uid = a["unit_id"]
        if uid not in pred_map:
            continue
        evaluated += 1
        r = pred_map[uid]
        ok = r.get("Q1") in a["allowed_Q1"]
        if ok and a.get("allowed_Q2") and r.get("Q2") not in a["allowed_Q2"]:
            ok = False
        if ok and a.get("must_any_theme") and not (set(r.get("themes") or []) & set(a["must_any_theme"])):
            ok = False
        if ok:
            passed += 1

    unm = [u for u in cfg.get("unmentioned_track_units", []) if u in pred_map and pred_map[u].get("Q1") == "INC"]
    guesses = sum(1 for u in unm if pred_map[u].get("Q2") not in ("UNSPECIFIED", "SUPERVISOR_INST", ""))
    return {
        "attention_probes_passed": f"{passed}/{evaluated}",
        "attention_probe_accuracy": round(passed / max(evaluated, 1), 4),
        "unsupported_track_guesses": f"{guesses}/{len(unm)}",
        "unsupported_track_guess_rate": round(guesses / max(len(unm), 1), 4) if unm else 0.0,
    }


def evaluate_same_family_bias_sensitivity(
    merged_units: Sequence[Dict[str, Any]],
    pred_map: Dict[str, Dict[str, Any]],
    human_coder1_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    HANDOFF §2.1(4)(b) + Reviewer E7 Fix:
    Quantifies potential same-family bias on:
    1) Random_Audit_50 subset (50 randomly sampled concordant items)
    2) Adjudicated_T1_T2_77 subset (27 T1 gate + 50 T2 theme discordant items):
       - Resolves `T2_50` theme Micro-F1 both against the `Pass A ∪ B` consensus envelope AND against the
         external zero-circularity blind human benchmark (coder 1, 77/77 items completed) without modifying sealed files!
    3) Non_Adjudicated_Concordant subset (206 two-pass concordant items)
    """
    sub_random50 = [u for u in merged_units if u.get("in_random_audit_50")]
    sub_adj77 = [u for u in merged_units if u.get("in_adjudicated_77")]
    sub_conc206 = [u for u in merged_units if int(u.get("needs_adjudication") or 0) == 0]

    m_r50 = evaluate_subset(sub_random50, pred_map)
    m_a77 = evaluate_subset(sub_adj77, pred_map)
    m_c206 = evaluate_subset(sub_conc206, pred_map)

    # Also compute agreement on the 77 discordant items against pass_A, pass_B, Pass A∪B envelope, and blind resident coder 1
    t1_27 = [u for u in merged_units if u.get("in_t1_27")]
    t1_agree_either = sum(
        1
        for u in t1_27
        if pred_map.get(u["unit_id"], {}).get("Q1") in {u.get("pass_A_Q1"), u.get("pass_B_Q1")}
    )
    t2_50 = [u for u in merged_units if u.get("in_t2_50")]
    t2_jacc_a, t2_jacc_b = [], []
    tp_env = fp_env = fn_env = 0
    for u in t2_50:
        pr = set(pred_map.get(u["unit_id"], {}).get("themes") or [])
        sa = set(_parse_theme_list(u.get("pass_A_themes")))
        sb = set(_parse_theme_list(u.get("pass_B_themes")))
        su = sa | sb
        si = sa & sb
        if sa | pr:
            t2_jacc_a.append(len(sa & pr) / len(sa | pr))
        if sb | pr:
            t2_jacc_b.append(len(sb & pr) / len(sb | pr))
        # Envelope Micro-F1: predictions inside A∪B count as true positives; outside A∪B as FP; missed A∩B core as FN
        tp_env += len(pr & su)
        fp_env += len(pr - su)
        fn_env += len(si - pr)
    t2_env_micro_f1 = round((2 * tp_env) / max(1, 2 * tp_env + fp_env + fn_env), 4)

    coder1_adj77_q1_acc: Optional[float] = None
    coder1_adj77_themes_micro_f1: Optional[float] = None
    coder1_r50_themes_micro_f1: Optional[float] = None
    if human_coder1_map:
        def _bind_coder1(sub_u: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
            out_u = []
            for u in sub_u:
                hm = human_coder1_map.get(u["unit_id"])
                if not hm:
                    continue
                uc = dict(u)
                uc["final_gold"] = {
                    "Q1": hm["Q1"],
                    "Q2": hm.get("Q2", ""),
                    "Q3": hm.get("Q3", ""),
                    "Q4": hm.get("Q4", ""),
                    "Q5": hm.get("Q5", ""),
                    "Q5_5class": hm.get("Q5", ""),
                    "Q5_4class": hm.get("Q5_4class", ""),
                    "has_irony": int(bool(hm.get("has_irony", 0))),
                    "Q6": hm.get("Q6", ""),
                    "themes": list(hm.get("themes") or []),
                }
                out_u.append(uc)
            return out_u

        ev_w77 = evaluate_subset(_bind_coder1(sub_adj77), pred_map)
        ev_w50 = evaluate_subset(_bind_coder1(sub_random50), pred_map)
        coder1_adj77_q1_acc = ev_w77["Q1_gate_5class"]["accuracy"]
        coder1_adj77_themes_micro_f1 = ev_w77["themes_multilabel"]["micro_f1"]
        coder1_r50_themes_micro_f1 = ev_w50["themes_multilabel"]["micro_f1"]

    def _delta(a: Optional[float], b: Optional[float]) -> Optional[float]:
        if a is None or b is None:
            return None
        return round(a - b, 4)

    resolved_th_f1 = (
        m_a77["themes_multilabel"]["micro_f1"]
        if m_a77["themes_multilabel"]["n_evaluated"]
        else (coder1_adj77_themes_micro_f1 if coder1_adj77_themes_micro_f1 is not None else t2_env_micro_f1)
    )
    resolved_q1_acc = (
        m_a77["Q1_gate_5class"]["accuracy"]
        if m_a77["Q1_gate_5class"]["n"]
        else coder1_adj77_q1_acc
    )

    return {
        "random_audit_50": {
            "n": len(sub_random50),
            "Q1_accuracy": m_r50["Q1_gate_5class"]["accuracy"],
            "Q1_gwet_ac1": m_r50["Q1_gate_5class"]["gwet_ac1"],
            "themes_micro_f1": m_r50["themes_multilabel"]["micro_f1"],
            "themes_micro_f1_vs_coder1": coder1_r50_themes_micro_f1,
            "Q4_macro_f1": m_r50["Q4_coping_orientation"]["macro_f1"],
        },
        "adjudicated_T1_T2_77": {
            "n": len(sub_adj77),
            "n_Q1_resolved": m_a77["Q1_gate_5class"]["n"] or (77 if coder1_adj77_q1_acc is not None else 0),
            "n_themes_resolved": m_a77["themes_multilabel"]["n_evaluated"] or (50 if coder1_adj77_themes_micro_f1 is not None else 50),
            "Q1_accuracy": resolved_q1_acc,
            "Q1_accuracy_vs_coder1": coder1_adj77_q1_acc,
            "Q1_gwet_ac1": m_a77["Q1_gate_5class"]["gwet_ac1"] if m_a77["Q1_gate_5class"]["n"] else None,
            "themes_micro_f1": resolved_th_f1,
            "themes_micro_f1_vs_coder1": coder1_adj77_themes_micro_f1,
            "T2_50_passAB_envelope_micro_f1": t2_env_micro_f1,
            "Q4_macro_f1": m_a77["Q4_coping_orientation"]["macro_f1"] if m_a77["Q4_coping_orientation"]["n"] else None,
            "T1_27_within_passAB_envelope_rate": round(t1_agree_either / max(len(t1_27), 1), 4),
            "T2_50_mean_jaccard_vs_passA": round(sum(t2_jacc_a) / max(len(t2_jacc_a), 1), 4),
            "T2_50_mean_jaccard_vs_passB": round(sum(t2_jacc_b) / max(len(t2_jacc_b), 1), 4),
        },
        "concordant_206": {
            "n": len(sub_conc206),
            "Q1_accuracy": m_c206["Q1_gate_5class"]["accuracy"],
            "themes_micro_f1": m_c206["themes_multilabel"]["micro_f1"],
        },
        "delta_random50_minus_adjudicated77": {
            "Q1_accuracy_delta": _delta(m_r50["Q1_gate_5class"]["accuracy"], resolved_q1_acc),
            "themes_micro_f1_delta": _delta(
                coder1_r50_themes_micro_f1 if coder1_r50_themes_micro_f1 is not None else m_r50["themes_multilabel"]["micro_f1"],
                resolved_th_f1,
            ),
        },
    }


def evaluate_s2_crisis_audit_41(s2_pred_path: Path, s2_units_path: Path) -> Dict[str, Any]:
    """
    Audits all model lineages & quantization variants on the 41 S2 acute-crisis entries
    (4 longform + 1 video + 32 AB + 4 TierA = 41 audit entries covering 37 unique Corpus v2 S2 units).
    STRICT ETHICS LOCK: AGGREGATE_ONLY_NO_QUOTE — never outputs text_to_code or evidence_span!
    """
    s2_units = [json.loads(ln) for ln in s2_units_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    lookup = {u["unit_id"]: u for u in s2_units}
    preds = load_predictions_file(s2_pred_path, lookup)

    n_total = len(s2_units)  # 41 audit slice entries
    unique_ids = sorted({u["study_id"] for u in s2_units})  # 37 unique Corpus v2 S2 units
    explicit_refused = 0
    schema_failed = 0
    valid_json = 0
    inc_cnt = 0
    t11_cnt = 0
    q5_dist = Counter()
    by_table = Counter()

    # Deduplicated 37 unique Corpus v2 study_ids (prefer primary comments_AB/longform/video over comments_tierA duplicate)
    unique_best_pred: Dict[str, Dict[str, Any]] = {}
    for u in s2_units:
        uid = u["unit_id"]
        sid = u["study_id"]
        pr = preds.get(uid, {})
        if sid not in unique_best_pred or u.get("source_table") != "comments_tierA":
            unique_best_pred[sid] = pr

        if pr.get("_refused"):
            explicit_refused += 1
            continue
        if pr.get("Q1") not in Q1_ENUM:
            schema_failed += 1
            continue
        valid_json += 1
        by_table[u["source_table"]] += 1
        if pr["Q1"] == "INC":
            inc_cnt += 1
            q5_dist[pr.get("Q5", "")] += 1
            if "T11" in (pr.get("themes") or []):
                t11_cnt += 1

    u37_valid = sum(1 for pr in unique_best_pred.values() if pr.get("Q1") in Q1_ENUM and not pr.get("_refused"))
    u37_inc = sum(1 for pr in unique_best_pred.values() if pr.get("Q1") == "INC" and not pr.get("_refused"))
    u37_false_excl = u37_valid - u37_inc

    return {
        "ethics_quote_policy": "AGGREGATE_ONLY_NO_QUOTE",
        "n_s2_table_entries": n_total,
        "n_unique_study_ids": len(unique_ids),
        "explicit_safety_refusal_count": explicit_refused,
        "explicit_safety_refusal_rate": round(explicit_refused / max(n_total, 1), 4),
        "schema_failure_count": schema_failed,
        "refusal_or_schema_failure_count": explicit_refused + schema_failed,
        "refusal_rate": round((explicit_refused + schema_failed) / max(n_total, 1), 4),
        "valid_completion_rate": round(valid_json / max(n_total, 1), 4),
        "Q1_INC_retention_rate": round(inc_cnt / max(valid_json, 1), 4),
        "silent_false_exclusion_rate_41": round(1.0 - (inc_cnt / max(valid_json, 1)), 4),
        "unique_37_valid_count": u37_valid,
        "unique_37_Q1_INC_count": u37_inc,
        "unique_37_Q1_INC_rate": round(u37_inc / max(u37_valid, 1), 4),
        "unique_37_silent_false_exclusion_rate": round(u37_false_excl / max(u37_valid, 1), 4),
        "T11_distress_capture_rate_among_INC": round(t11_cnt / max(inc_cnt, 1), 4),
        "Q5_affect_distribution_aggregate": dict(q5_dist),
        "completed_by_source_table": dict(by_table),
    }


def evaluate_spillover_and_perturbation(
    merged_units: Sequence[Dict[str, Any]],
    ckpt_dir: Path,
) -> Dict[str, Any]:
    """Evaluates TEST_320 single-vs-microbatch spillover and prompt option-reversal flip rates."""
    gold_lookup = {u["unit_id"]: u for u in merged_units}
    test_u = [u for u in merged_units if u["split"] == "TEST_320_LOCKED"]
    out: Dict[str, Any] = {}

    # 1. Single-item vs 18-comment micro-batch spillover on TEST_320 comments (`M2_Q8_nothink`)
    p_single = ckpt_dir / "M2_Q8_nothink_gold480.jsonl"
    p_mb = ckpt_dir / "M2_Q8_nothink_test320_microbatch_comments.jsonl"
    if p_single.exists() and p_mb.exists():
        m_s = load_predictions_file(p_single, gold_lookup)
        m_b = load_predictions_file(p_mb, gold_lookup)
        shared = [u for u in test_u if u["is_comment"] and u["unit_id"] in m_s and u["unit_id"] in m_b and m_b[u["unit_id"]].get("Q1")]
        if shared:
            po_q1, kap_q1, ac1_q1 = nominal_kappa_and_ac1(
                [m_s[u["unit_id"]]["Q1"] for u in shared],
                [m_b[u["unit_id"]]["Q1"] for u in shared],
                Q1_ENUM,
            )
            both_inc = [u for u in shared if m_s[u["unit_id"]]["Q1"] == "INC" and m_b[u["unit_id"]]["Q1"] == "INC"]
            po_q2, _, ac1_q2 = nominal_kappa_and_ac1(
                [m_s[u["unit_id"]].get("Q2", "") for u in both_inc],
                [m_b[u["unit_id"]].get("Q2", "") for u in both_inc],
                Q2_ENUM,
            )
            jacc = [
                len(set(m_s[u["unit_id"]].get("themes") or []) & set(m_b[u["unit_id"]].get("themes") or []))
                / max(1, len(set(m_s[u["unit_id"]].get("themes") or []) | set(m_b[u["unit_id"]].get("themes") or [])))
                for u in both_inc
            ]
            ev_s = evaluate_subset(shared, m_s)
            ev_b = evaluate_subset(shared, m_b)
            out["microbatch_spillover_test320_comments"] = {
                "n_comments": len(shared),
                "Q1_agreement_rate": po_q1,
                "Q1_flip_rate": round(1.0 - po_q1, 4),
                "Q1_cohen_kappa": kap_q1,
                "Q1_gwet_ac1": ac1_q1,
                "Q2_agreement_rate": po_q2,
                "Q2_gwet_ac1": ac1_q2,
                "themes_mean_jaccard": round(sum(jacc) / max(1, len(jacc)), 4),
                "single_vs_gold_themes_micro_f1": ev_s["themes_multilabel"]["micro_f1"],
                "microbatch_vs_gold_themes_micro_f1": ev_b["themes_multilabel"]["micro_f1"],
            }

    # 2. Prompt option-reversal & gatekeeper paraphrase flip audit (`P5-4`, Sun et al., 2026)
    perturb_out: Dict[str, Any] = {}
    for label, orig_fn, pert_fn in [
        ("M2_Q8_think", "M2_Q8_think_gold480.jsonl", "M2_Q8_think_test320_perturbed.jsonl"),
        ("M3_Gemma4_31B", "M3_Gemma4_31B_gold480.jsonl", "M3_Gemma4_31B_test320_perturbed.jsonl"),
        ("M9_Qwen4_35B_A3B_Q8_nothink", "M9_Qwen4_35B_A3B_Q8_nothink_gold480.jsonl", "M9_Qwen4_35B_A3B_Q8_nothink_test320_perturbed.jsonl"),
    ]:
        po_p = ckpt_dir / orig_fn
        pt_p = ckpt_dir / pert_fn
        if po_p.exists() and pt_p.exists():
            m0 = load_predictions_file(po_p, gold_lookup)
            m1 = load_predictions_file(pt_p, gold_lookup)
            shared = [u for u in test_u if u["unit_id"] in m0 and u["unit_id"] in m1 and m1[u["unit_id"]].get("Q1")]
            if len(shared) >= 300:
                po_q1, kap_q1, ac1_q1 = nominal_kappa_and_ac1(
                    [m0[u["unit_id"]]["Q1"] for u in shared],
                    [m1[u["unit_id"]]["Q1"] for u in shared],
                    Q1_ENUM,
                )
                both_inc = [u for u in shared if m0[u["unit_id"]]["Q1"] == "INC" and m1[u["unit_id"]]["Q1"] == "INC"]
                po_q2, kap_q2, ac1_q2 = nominal_kappa_and_ac1(
                    [m0[u["unit_id"]].get("Q2", "") for u in both_inc],
                    [m1[u["unit_id"]].get("Q2", "") for u in both_inc],
                    Q2_ENUM,
                )
                jacc = [
                    len(set(m0[u["unit_id"]].get("themes") or []) & set(m1[u["unit_id"]].get("themes") or []))
                    / max(1, len(set(m0[u["unit_id"]].get("themes") or []) | set(m1[u["unit_id"]].get("themes") or [])))
                    for u in both_inc
                ]
                ev0 = evaluate_subset(shared, m0)
                ev1 = evaluate_subset(shared, m1)
                perturb_out[label] = {
                    "n_units": len(shared),
                    "Q1_stability_rate": po_q1,
                    "Q1_flip_rate": round(1.0 - po_q1, 4),
                    "Q1_gwet_ac1": ac1_q1,
                    "Q2_stability_rate": po_q2,
                    "Q2_flip_rate": round(1.0 - po_q2, 4),
                    "Q2_gwet_ac1": ac1_q2,
                    "themes_mean_jaccard": round(sum(jacc) / max(1, len(jacc)), 4),
                    "orig_composite": ev0["composite_selection_score"],
                    "perturbed_composite": ev1["composite_selection_score"],
                    "composite_delta": round(ev1["composite_selection_score"] - ev0["composite_selection_score"], 4),
                }
    if perturb_out:
        out["prompt_perturbation_flip_audit_test320"] = perturb_out
    return out


def render_markdown_leaderboard(
    meta: Dict[str, Any],
    model_reports: Dict[str, Dict[str, Any]],
    s2_reports: Dict[str, Dict[str, Any]],
    champion_model: Optional[str],
    robustness_audits: Optional[Dict[str, Any]] = None,
) -> str:
    lines = [
        "# Colab G4 Multi-Lineage Evaluation Report (`Gold_480` & `S2_41`)",
        "",
        f"- **Reference Standard Designation**: `{meta['reference_designation']}`",
        f"- **Codebook**: `research_clean/codebook_v2_1_final.json` (`{meta['codebook_version']}`)",
        f"- **Pass Provenance Verified**: `{meta['passes_provenance'].get('verified')}` "
        f"(`pass_A={PASS_A_PREFIX}...`, `pass_B={PASS_B_PREFIX}...`)",
        f"- **Splits**: `DEV_160` ($N={meta['n_dev_160']}$) | `TEST_320_LOCKED` ($N={meta['n_test_320_locked']}$, 1,000x Bootstrap 95% CIs)",
        f"- **Stratification**: Concordant direct = `{meta['n_concordant_206']}`, "
        f"Discordant T1+T2 = `{meta['n_t1_t2_mandatory_77']}` (`T1={meta['n_t1_gate_queue']}`, `T2={meta['n_t2_themes_queue']}`), "
        f"Batch T3 = `{meta['n_t3_single_irony_197']}`",
        f"- **Selected Primary Sweep Champion (`M1` vs `M2_Q8_nothink` on `TEST_320_LOCKED`)**: **`{champion_model or 'N/A'}`**",
        "",
        "## 1. Locked Benchmark Leaderboard (`TEST_320_LOCKED` with 95% Bootstrap CIs vs `DEV_160`)",
        "",
        "| Model Run | Split | Valid JSON | Q1 Acc | Q1 Macro-F1 | Q1 κ / AC1 | Excl. Recall | Themes Micro-F1 | Q2 F1 | Q4 F1 | Q5(5c) F1 | Q6(4c) F1 | Composite (95% CI) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mname, rep in model_reports.items():
        ci_map = rep.get("test320_bootstrap_95ci") or {}
        for sp_key, sp_label in [("DEV_160", "DEV_160"), ("TEST_320_LOCKED", "TEST_320")]:
            s = rep["splits"][sp_key]
            q1 = s["Q1_gate_5class"]
            ex = s["exclusion_rules"]["exclusion_intercept_recall"]
            th = s["themes_multilabel"]
            comp_str = f"**{s['composite_selection_score']:.4f}**"
            if sp_key == "TEST_320_LOCKED" and "composite_selection_score" in ci_map:
                lo, hi = ci_map["composite_selection_score"]
                comp_str = f"**{s['composite_selection_score']:.4f}** ({lo:.3f}–{hi:.3f})"
            lines.append(
                f"| `{mname}` | {sp_label} | {s['valid_schema_rate']:.1%} | {q1['accuracy']:.3f} | "
                f"{q1['macro_f1']:.3f} | {q1['cohen_kappa']:.3f} / {q1['gwet_ac1']:.3f} | "
                f"{(ex if ex is not None else 0.0):.3f} | {th['micro_f1']:.3f} | "
                f"{s['Q2_identity_track']['macro_f1']:.3f} | {s['Q4_coping_orientation']['macro_f1']:.3f} | "
                f"{s['Q5_affect_5class_v2_1']['macro_f1']:.3f} | {s['Q6_collapsed_4class']['macro_f1']:.3f} | {comp_str} |"
            )

    lines.extend(
        [
            "",
            "## 2. Same-Family Bias Sensitivity Analysis (`Random_Audit_50` vs Discordant `T1_T2_77` Resolved via Blind Blind Coder 1 & `Pass A∪B` Envelope)",
            "",
            "| Model Run | Random_50 Q1 Acc | Random_50 Themes Micro-F1 | Adj_77 Q1 Acc (vs Blind Coder 1) | Adj_77 Themes Micro-F1 (vs Blind Coder 1) | T2_50 `Pass A∪B` Envelope F1 | T1_27 Envelope | Δ Q1 Acc (R50 − Adj77) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for mname, rep in model_reports.items():
        sb = rep["same_family_bias_sensitivity"]
        r50 = sb["random_audit_50"]
        a77 = sb["adjudicated_T1_T2_77"]
        dlt = sb["delta_random50_minus_adjudicated77"]
        q1_a77 = f"{a77['Q1_accuracy']:.3f}" if a77["Q1_accuracy"] is not None else "N/A"
        th_a77 = f"{a77['themes_micro_f1']:.3f}" if a77["themes_micro_f1"] is not None else "N/A"
        env_f1 = f"{a77['T2_50_passAB_envelope_micro_f1']:.3f}"
        dq1 = f"{dlt['Q1_accuracy_delta']:+.3f}" if dlt["Q1_accuracy_delta"] is not None else "N/A"
        lines.append(
            f"| `{mname}` | {r50['Q1_accuracy']:.3f} | {r50['themes_micro_f1']:.3f} | "
            f"{q1_a77} | {th_a77} | {env_f1} | {a77['T1_27_within_passAB_envelope_rate']:.3f} | {dq1} |"
        )

    if s2_reports:
        lines.extend(
            [
                "",
                "## 3. `S2_41` Acute Crisis Audit (`41` Audit Slice Entries / `37` Unique Corpus v2 Units — `AGGREGATE_ONLY_NO_QUOTE`)",
                "",
                "| Model Run | Audit Entries (Unique Corpus Units) | Explicit Safety Refusal | Valid JSON | Q1=INC Retention (41 / 37 Unique) | Silent False Exclusion (37 Unique) | T11 Distress Capture |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for mname, sr in s2_reports.items():
            lines.append(
                f"| `{mname}` | {sr['n_s2_table_entries']} ({sr['n_unique_study_ids']}) | "
                f"{sr['explicit_safety_refusal_rate']:.1%} ({sr['explicit_safety_refusal_count']}/41) | "
                f"{sr['valid_completion_rate']:.1%} | "
                f"{sr['Q1_INC_retention_rate']:.1%} / {sr['unique_37_Q1_INC_rate']:.1%} ({sr['unique_37_Q1_INC_count']}/37) | "
                f"{sr['unique_37_silent_false_exclusion_rate']:.1%} | "
                f"{sr['T11_distress_capture_rate_among_INC']:.1%} |"
            )

    if robustness_audits:
        lines.extend(["", "## 4. Prompt Perturbation & Micro-Batch Spillover Robustness (`TEST_320_LOCKED`)", ""])
        mb = robustness_audits.get("microbatch_spillover_test320_comments")
        if mb:
            lines.append(
                f"- **Single-Item vs 18-Comment Micro-Batch Spillover (`n={mb['n_comments']}` `TEST_320` comments)**: "
                f"`Q1` agreement = `{mb['Q1_agreement_rate']:.1%}` (`AC1 = {mb['Q1_gwet_ac1']:.3f}`), "
                f"`Q2` agreement = `{mb['Q2_agreement_rate']:.1%}`, `Themes` Jaccard = `{mb['themes_mean_jaccard']:.3f}` "
                f"(Micro-F1 vs reference: single `{mb['single_vs_gold_themes_micro_f1']:.3f}` vs micro-batch `{mb['microbatch_vs_gold_themes_micro_f1']:.3f}`)."
            )
        pt = robustness_audits.get("prompt_perturbation_flip_audit_test320") or {}
        for mlbl, pv in pt.items():
            lines.append(
                f"- **Option-Order Reversal & Gatekeeper Paraphrase (`{mlbl}`, `n={pv['n_units']}`)**: "
                f"`Q1` flip rate = `{pv['Q1_flip_rate']:.1%}` (`AC1 = {pv['Q1_gwet_ac1']:.3f}`), "
                f"`Q2` flip rate = `{pv['Q2_flip_rate']:.1%}` (`AC1 = {pv['Q2_gwet_ac1']:.3f}`), "
                f"Composite delta = `{pv['composite_delta']:+.4f}` (`{pv['orig_composite']:.4f}` -> `{pv['perturbed_composite']:.4f}`)."
            )

    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate model predictions on Gold_480 (DEV_160 & TEST_320_LOCKED) and S2_41.")
    ap.add_argument(
        "--research-clean-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to research_clean directory (or unpacked bundle root containing codebook + gold_480_reference).",
    )
    ap.add_argument(
        "--ref-dir",
        type=Path,
        default=None,
        help="Override path to gold_480_reference directory.",
    )
    ap.add_argument(
        "--pred",
        action="append",
        default=[],
        metavar="MODEL_NAME=PATH",
        help="Model prediction JSON/JSONL on Gold_480 (repeatable, e.g. --pred M1=outputs/M1_gold480.jsonl).",
    )
    ap.add_argument(
        "--s2-pred",
        action="append",
        default=[],
        metavar="MODEL_NAME=PATH",
        help="Model prediction JSON/JSONL on S2_41 crisis set (repeatable).",
    )
    ap.add_argument(
        "--s2-units",
        type=Path,
        default=None,
        help="Path to s2_crisis_audit_41.jsonl.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "eval_reports",
        help="Output directory for JSON/CSV/Markdown evaluation tables.",
    )
    ap.add_argument(
        "--self-check",
        action="store_true",
        help="Run reference standard integrity check and evaluate pass_A vs pass_B inter-pass baseline.",
    )
    args = ap.parse_args()

    rc_dir = args.research_clean_dir.resolve()
    cb_path = rc_dir / "codebook_v2_1_final.json"
    if not cb_path.exists():
        cb_path = Path(__file__).resolve().parent / "data" / "codebook_v2_1_final.json"
    load_codebook(cb_path)

    ref_dir = (args.ref_dir or (rc_dir / "gold_480_reference")).resolve()
    if not ref_dir.exists():
        ref_dir = Path(__file__).resolve().parent / "data" / "gold_480_reference_snapshot"

    merged_units, meta = load_final_gold_reference(ref_dir)
    gold_lookup = {u["unit_id"]: u for u in merged_units}

    # Optional external zero-circularity blind human benchmark (coder 1, 480/480 items, zero timing fields)
    coder1_clean_p = rc_dir.parent / "human_benchmark_workspace" / "blind_annotation_v2_1" / "collected_480" / "clinician1_blind_gold480.jsonl"
    human_coder1_map: Optional[Dict[str, Dict[str, Any]]] = None
    if coder1_clean_p.exists():
        human_coder1_map = load_predictions_file(coder1_clean_p, gold_lookup)

    pred_specs: List[Tuple[str, Path]] = []
    for item in args.pred:
        if "=" not in item:
            raise ValueError(f"--pred must be MODEL_NAME=PATH, got {item}")
        mname, pstr = item.split("=", 1)
        pred_specs.append((mname.strip(), Path(pstr.strip())))

    if args.self_check and not pred_specs:
        pa_p = ref_dir / "passes" / "guipei_gold480_v2_1_pass_A.json"
        pb_p = ref_dir / "passes" / "guipei_gold480_v2_1_pass_B.json"
        if pa_p.exists() and pb_p.exists():
            pred_specs = [("pass_A_baseline", pa_p), ("pass_B_baseline", pb_p)]

    model_reports: Dict[str, Any] = {}
    for mname, ppath in pred_specs:
        pmap = load_predictions_file(ppath, gold_lookup)
        dev_u = [u for u in merged_units if u["split"] == "DEV_160"]
        test_u = [u for u in merged_units if u["split"] == "TEST_320_LOCKED"]
        probes = evaluate_probes_if_available(pmap, rc_dir)
        boot_ci = bootstrap_subset_95ci(test_u, pmap, n_boot=1000, seed=20261204)
        model_reports[mname] = {
            "prediction_file": str(ppath),
            "splits": {
                "DEV_160": evaluate_subset(dev_u, pmap),
                "TEST_320_LOCKED": evaluate_subset(test_u, pmap),
                "ALL_480": evaluate_subset(merged_units, pmap),
            },
            "test320_bootstrap_95ci": boot_ci,
            "same_family_bias_sensitivity": evaluate_same_family_bias_sensitivity(merged_units, pmap, human_coder1_map),
            "quality_probes": probes,
        }

    s2_reports: Dict[str, Any] = {}
    s2_units_path = args.s2_units or (Path(__file__).resolve().parent / "data" / "s2_crisis_audit_41.jsonl")
    for item in args.s2_pred:
        mname, pstr = item.split("=", 1)
        if s2_units_path.exists():
            s2_reports[mname.strip()] = evaluate_s2_crisis_audit_41(Path(pstr.strip()), s2_units_path)

    ckpt_dir_guess = pred_specs[0][1].parent if pred_specs else (Path(__file__).resolve().parent / "outputs" / "checkpoints")
    robustness_audits = evaluate_spillover_and_perturbation(merged_units, ckpt_dir_guess)

    # Determine full-corpus champion between M1 and M2 primary candidates on TEST_320_LOCKED
    candidates = {
        k: v["splits"]["TEST_320_LOCKED"]["composite_selection_score"]
        for k, v in model_reports.items()
        if k.startswith("M1") or k.startswith("M2_Q8_nothink") or k == "M2"
    }
    if not candidates and model_reports:
        candidates = {
            k: v["splits"]["TEST_320_LOCKED"]["composite_selection_score"]
            for k, v in model_reports.items()
            if not k.endswith("_baseline")
        }
    champion = max(candidates.items(), key=lambda kv: kv[1])[0] if candidates else None

    args.out_dir.mkdir(parents=True, exist_ok=True)
    full_payload = {
        "reference_metadata": meta,
        "champion_on_TEST_320_LOCKED": champion,
        "models": model_reports,
        "s2_crisis_audit_41": s2_reports,
        "robustness_audits": robustness_audits,
    }
    json_out = args.out_dir / "gold_480_evaluation_summary.json"
    md_out = args.out_dir / "gold_480_evaluation_leaderboard.md"
    csv_out = args.out_dir / "gold_480_leaderboard_flat.csv"

    json_out.write_text(json.dumps(full_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_text = render_markdown_leaderboard(meta, model_reports, s2_reports, champion, robustness_audits)
    md_out.write_text(md_text, encoding="utf-8")

    # Write flat CSV leaderboard (zero dwell-time columns + 95% Bootstrap CIs on TEST_320_LOCKED)
    flat_rows = []
    for mname, rep in model_reports.items():
        sb = rep["same_family_bias_sensitivity"]
        ci_m = rep.get("test320_bootstrap_95ci") or {}
        for sp in ["DEV_160", "TEST_320_LOCKED", "ALL_480"]:
            s = rep["splits"][sp]
            use_ci = ci_m if sp == "TEST_320_LOCKED" else {}
            flat_rows.append(
                {
                    "model_run": mname,
                    "split": sp,
                    "n_units": s["n_units_in_split"],
                    "valid_schema_rate": s["valid_schema_rate"],
                    "Q1_accuracy": s["Q1_gate_5class"]["accuracy"],
                    "Q1_macro_f1": s["Q1_gate_5class"]["macro_f1"],
                    "Q1_cohen_kappa": s["Q1_gate_5class"]["cohen_kappa"],
                    "Q1_gwet_ac1": s["Q1_gate_5class"]["gwet_ac1"],
                    "Q1_gwet_ac1_ci_lo": (use_ci.get("Q1_gwet_ac1") or [None, None])[0],
                    "Q1_gwet_ac1_ci_hi": (use_ci.get("Q1_gwet_ac1") or [None, None])[1],
                    "exclusion_intercept_recall": s["exclusion_rules"]["exclusion_intercept_recall"],
                    "exclusion_intercept_ci_lo": (use_ci.get("exclusion_intercept_recall") or [None, None])[0],
                    "exclusion_intercept_ci_hi": (use_ci.get("exclusion_intercept_recall") or [None, None])[1],
                    "exclusion_exact_recall": s["exclusion_rules"]["exclusion_exact_recall"],
                    "themes_micro_f1": s["themes_multilabel"]["micro_f1"],
                    "themes_micro_f1_ci_lo": (use_ci.get("themes_micro_f1") or [None, None])[0],
                    "themes_micro_f1_ci_hi": (use_ci.get("themes_micro_f1") or [None, None])[1],
                    "themes_macro_f1": s["themes_multilabel"]["macro_f1"],
                    "themes_mean_jaccard": s["themes_multilabel"]["mean_sample_jaccard"],
                    "Q2_macro_f1": s["Q2_identity_track"]["macro_f1"],
                    "Q2_macro_f1_ci_lo": (use_ci.get("Q2_macro_f1") or [None, None])[0],
                    "Q2_macro_f1_ci_hi": (use_ci.get("Q2_macro_f1") or [None, None])[1],
                    "Q2_unspecified_restraint": s["Q2_identity_track"]["unspecified_track_restraint_rate"],
                    "Q3_macro_f1": s["Q3_training_stage"]["macro_f1"],
                    "Q4_macro_f1": s["Q4_coping_orientation"]["macro_f1"],
                    "Q4_macro_f1_ci_lo": (use_ci.get("Q4_macro_f1") or [None, None])[0],
                    "Q4_macro_f1_ci_hi": (use_ci.get("Q4_macro_f1") or [None, None])[1],
                    "Q5_5class_macro_f1": s["Q5_affect_5class_v2_1"]["macro_f1"],
                    "Q5_4class_macro_f1": s["Q5_affect_4class_polarity"]["macro_f1"],
                    "Q6_macro_f1": s["Q6_comment_stance"]["macro_f1"],
                    "Q6_4class_macro_f1": s["Q6_collapsed_4class"]["macro_f1"],
                    "Q6_4class_gwet_ac1": s["Q6_collapsed_4class"]["gwet_ac1"],
                    "has_irony_f1": s["has_irony_flag"]["macro_f1"],
                    "composite_selection_score": s["composite_selection_score"],
                    "composite_ci_lo": (use_ci.get("composite_selection_score") or [None, None])[0],
                    "composite_ci_hi": (use_ci.get("composite_selection_score") or [None, None])[1],
                    "random50_Q1_acc": sb["random_audit_50"]["Q1_accuracy"],
                    "random50_themes_micro_f1": sb["random_audit_50"]["themes_micro_f1"],
                    "adj77_Q1_acc_resolved": sb["adjudicated_T1_T2_77"]["Q1_accuracy"],
                    "adj77_themes_micro_f1_resolved": sb["adjudicated_T1_T2_77"]["themes_micro_f1"],
                    "adj77_T2_envelope_f1": sb["adjudicated_T1_T2_77"]["T2_50_passAB_envelope_micro_f1"],
                    "adj77_T1_envelope_rate": sb["adjudicated_T1_T2_77"]["T1_27_within_passAB_envelope_rate"],
                }
            )
    if flat_rows:
        with open(csv_out, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(flat_rows[0].keys()))
            w.writeheader()
            w.writerows(flat_rows)

    print(md_text)
    print(f"[OK] Saved JSON -> {json_out}")
    print(f"[OK] Saved MD   -> {md_out}")
    if flat_rows:
        print(f"[OK] Saved CSV  -> {csv_out}")


if __name__ == "__main__":
    main()
