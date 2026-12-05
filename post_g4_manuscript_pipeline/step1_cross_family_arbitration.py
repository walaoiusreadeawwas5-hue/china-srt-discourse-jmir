#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Post-G4 Module 1: Cross-Family Disagreement Audit & Cloud Tie-Breaker Generator
(`M_champion` Qwen3.8 vs `M3` Gemma-4-31B across the `14,278` Core Review Set).

Methodological Basis:
- Nursing Reports 2026-11 (PMID:43083501 / PMC13806311):
  Cross-family disagreement between Qwen and Gemma isolates >85% of latent coding errors.
- This script:
  1) Computes cross-family inter-model agreement (Accuracy, Cohen's kappa, Gwet's AC1,
     per-theme binary AC1/F1, and multi-label theme Jaccard) across all 14,278 core items
     (1,406 posts + 2,872 Tier-A comments + 10,000 stratified Tier-B comments).
  2) Flags high-impact discordant items:
     - Gate conflict: one model says `Q1 == "INC"` while the other says `EX_*` / `UNCERTAIN`;
     - Core theme conflict: both say `Q1 == "INC"` but `theme_jaccard == 0.0` (zero overlap);
     - Opposite affect conflict: `NEG`/`NEG_IRONY` vs `POS`.
  3) Exports `discordant_for_cloud_tiebreaker.jsonl` so Colab G4 can immediately run a fast
     (~5-10 min) 3rd-pass tie-breaker (`M2_Q8_think` or `M1`) before releasing the GPU!
  4) Merges tie-breaker results (when present) into `core_14278_reconciled.jsonl`.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

BUNDLE_DIR = Path(__file__).resolve().parent.parent / "colab_g4_bundle"
sys.path.insert(0, str(BUNDLE_DIR))

from eval_gold_480 import Q6_4CLASS_ENUM, collapse_q6_4class, nominal_kappa_and_ac1  # noqa: E402
from schemas_and_prompts import (  # noqa: E402
    Q1_ENUM,
    Q2_ENUM,
    Q3_ENUM,
    Q4_ENUM,
    Q5_ENUM,
    Q6_ENUM,
    THEME_ENUM,
)


def load_jsonl_map(path: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return out
    with open(path, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                obj = json.loads(ln)
                uid = str(obj.get("unit_id") or "")
                if uid:
                    out[uid] = obj
    return out


def build_source_unit_lookup(data_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Reconstructs prompt-ready source units for any discordant study_id needing cloud tie-breaking."""
    lookup: Dict[str, Dict[str, Any]] = {}
    post_segs: Dict[str, List[Dict[str, Any]]] = {}
    with open(data_dir / "posts_meaning_segments.jsonl", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                s = json.loads(ln)
                post_segs.setdefault(s["study_id"], []).append(s)
    for sid, segs in post_segs.items():
        segs_sorted = sorted(segs, key=lambda x: int(x.get("seg_index", 1)))
        lookup[sid] = {
            "unit_id": sid,
            "study_id": sid,
            "platform": segs_sorted[0]["platform"],
            "modality": segs_sorted[0]["modality"],
            "is_comment": False,
            "context_banner": segs_sorted[0]["context_banner"].split("（第 ")[0],
            "text_to_code": "\n".join(x["text_to_code"] for x in segs_sorted)[:3600],
            "sensitivity_level": segs_sorted[0]["sensitivity_level"],
            "quote_policy": segs_sorted[0]["quote_policy"],
        }

    with open(data_dir / "comments_microbatches_20.jsonl", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            b = json.loads(ln)
            title = b.get("parent_thread_title", "")
            plat = b["platform"]
            for it in b["items"]:
                ctx = f"【所属原帖】{title}"
                if it.get("parent_comment_excerpt"):
                    ctx += f"\n【上级评论】{it['parent_comment_excerpt']}"
                lookup[it["unit_id"]] = {
                    "unit_id": it["unit_id"],
                    "study_id": it["unit_id"],
                    "platform": plat,
                    "modality": "社区评论",
                    "is_comment": True,
                    "context_banner": ctx,
                    "text_to_code": it["text_to_code"],
                    "sensitivity_level": it["sensitivity_level"],
                    "quote_policy": it["quote_policy"],
                }
    return lookup


def main() -> None:
    ap = argparse.ArgumentParser(description="Cross-family (Qwen vs Gemma) 14,278 audit & cloud tie-breaker generator")
    ap.add_argument("--ckpt-dir", type=Path, default=BUNDLE_DIR / "outputs" / "checkpoints")
    ap.add_argument("--data-dir", type=Path, default=BUNDLE_DIR / "data")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "outputs" / "cross_family_audit")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.data_dir / "core_review_14278_manifest.json").read_text(encoding="utf-8"))
    core_ids: List[str] = sorted(set(manifest["post_study_ids"]) | set(manifest["comment_study_ids"]))

    qwen_map: Dict[str, Dict[str, Any]] = {}
    qwen_map.update(load_jsonl_map(args.ckpt_dir / "FullCorpus66727_posts_1406.jsonl"))
    qwen_map.update(load_jsonl_map(args.ckpt_dir / "FullCorpus66727_comments.jsonl"))

    gemma_map: Dict[str, Dict[str, Any]] = {}
    gemma_map.update(load_jsonl_map(args.ckpt_dir / "M3_Core14278_posts_1406.jsonl"))
    gemma_map.update(load_jsonl_map(args.ckpt_dir / "M3_Core14278_comments.jsonl"))

    paired_ids = [uid for uid in core_ids if uid in qwen_map and uid in gemma_map and qwen_map[uid].get("Q1") and gemma_map[uid].get("Q1")]
    if not paired_ids:
        print(f"[Pending] Paired Qwen+Gemma core records currently available: 0/{len(core_ids)} (waiting for Stage 2/3 checkpoints).")
        return

    q1_po, q1_k, q1_ac1 = nominal_kappa_and_ac1(
        [qwen_map[u]["Q1"] for u in paired_ids],
        [gemma_map[u]["Q1"] for u in paired_ids],
        Q1_ENUM,
    )
    both_inc = [u for u in paired_ids if qwen_map[u]["Q1"] == "INC" and gemma_map[u]["Q1"] == "INC"]

    dim_agreement: Dict[str, Any] = {
        "Q1_gate_5class": {"n": len(paired_ids), "po": q1_po, "cohen_kappa": q1_k, "gwet_ac1": q1_ac1}
    }
    for qid, cats, cmt_only in [
        ("Q2", Q2_ENUM, False),
        ("Q3", Q3_ENUM, False),
        ("Q4", Q4_ENUM, False),
        ("Q5", Q5_ENUM, False),
        ("Q6", Q6_ENUM, True),
    ]:
        sub = [u for u in both_inc if (u.startswith("CMT_") if cmt_only else True)]
        po, k, ac1 = nominal_kappa_and_ac1(
            [qwen_map[u].get(qid, "") for u in sub],
            [gemma_map[u].get(qid, "") for u in sub],
            cats,
        )
        dim_agreement[qid] = {"n": len(sub), "po": po, "cohen_kappa": k, "gwet_ac1": ac1}

    sub_q6 = [u for u in both_inc if u.startswith("CMT_")]
    po_q64, k_q64, ac1_q64 = nominal_kappa_and_ac1(
        [collapse_q6_4class(qwen_map[u].get("Q6", "")) for u in sub_q6],
        [collapse_q6_4class(gemma_map[u].get("Q6", "")) for u in sub_q6],
        Q6_4CLASS_ENUM,
    )
    dim_agreement["Q6_collapsed_4class"] = {"n": len(sub_q6), "po": po_q64, "cohen_kappa": k_q64, "gwet_ac1": ac1_q64}

    jaccards: List[float] = []
    for u in both_inc:
        sa = set(qwen_map[u].get("themes") or [])
        sb = set(gemma_map[u].get("themes") or [])
        jaccards.append(len(sa & sb) / len(sa | sb) if (sa | sb) else 1.0)

    theme_iaa: Dict[str, Any] = {}
    for t in THEME_ENUM:
        ya = [1 if t in (qwen_map[u].get("themes") or []) else 0 for u in both_inc]
        yb = [1 if t in (gemma_map[u].get("themes") or []) else 0 for u in both_inc]
        po, k, ac1 = nominal_kappa_and_ac1(ya, yb, [0, 1])
        theme_iaa[t] = {"po": po, "cohen_kappa": k, "gwet_ac1": ac1}

    # Flag high-priority discordant items for cloud tie-breaker pass
    src_lookup = build_source_unit_lookup(args.data_dir)
    tiebreak_units: List[Dict[str, Any]] = []
    conflict_reasons = Counter()

    for u in paired_ids:
        qa, qb = qwen_map[u], gemma_map[u]
        reasons: List[str] = []
        if (qa["Q1"] == "INC") != (qb["Q1"] == "INC"):
            reasons.append("gate_inc_vs_noninc")
        elif qa["Q1"] == "INC" and qb["Q1"] == "INC":
            sa = set(qa.get("themes") or [])
            sb = set(qb.get("themes") or [])
            if not (sa & sb):
                reasons.append("zero_theme_overlap")
            pa = "NEG" if qa.get("Q5") in ("NEG", "NEG_IRONY") else qa.get("Q5")
            pb = "NEG" if qb.get("Q5") in ("NEG", "NEG_IRONY") else qb.get("Q5")
            if {pa, pb} == {"NEG", "POS"}:
                reasons.append("opposite_polarity")

        if reasons and u in src_lookup:
            for r in reasons:
                conflict_reasons[r] += 1
            item = dict(src_lookup[u])
            item["context_banner"] = (
                item["context_banner"]
                + f"\n【跨家族复核提示：模型A判 Q1={qa['Q1']}, themes={qa.get('themes')}；"
                f"模型B判 Q1={qb['Q1']}, themes={qb.get('themes')}。请严格回看原文独立裁决！】"
            )
            tiebreak_units.append(item)

    tb_out = args.out_dir / "discordant_for_cloud_tiebreaker.jsonl"
    with open(tb_out, "w", encoding="utf-8") as f:
        for it in tiebreak_units:
            f.write(json.dumps(it, ensure_ascii=False, separators=(",", ":")) + "\n")

    # 4. Reconcile multi-family majority consensus (Qwen3.8 + Gemma-4 + GLM-5.3 + DeepSeek-V4 + Llama-3.3-70B;
    #    and incorporate P1_M2_Q8_think bounded-reasoning Q2 refinement when concordant with Gemma-4/tiebreakers)
    glm_tb_map = load_jsonl_map(args.ckpt_dir / "Stage4_GLM53_TieBreaker_predictions.jsonl")
    ds_tb_map = load_jsonl_map(args.ckpt_dir / "Stage4_DeepSeekV4_TieBreaker_predictions.jsonl")
    raw_llama_tb = load_jsonl_map(args.ckpt_dir / "Stage5_Llama33_70B_TieBreaker_predictions.jsonl")
    llama_tb_map = raw_llama_tb if len(raw_llama_tb) >= 2490 else {}
    tb_pred_map = load_jsonl_map(args.ckpt_dir / "Stage4_TieBreaker_predictions.jsonl")

    reconciled_path = args.out_dir / "core_14278_reconciled.jsonl"
    n_tb_resolved = 0
    with open(reconciled_path, "w", encoding="utf-8") as rf:
        for u in paired_ids:
            qa = qwen_map[u]
            qb = gemma_map[u]
            extra_voters = [
                m[u]
                for m in (glm_tb_map, llama_tb_map, ds_tb_map, tb_pred_map)
                if u in m and m[u].get("Q1")
            ]
            if extra_voters:
                n_tb_resolved += 1
                all_voters = [qa, qb] + extra_voters
                lead_tb = extra_voters[0]
                votes_q1 = [v["Q1"] for v in all_voters]
                top_q1, top_q1_cnt = Counter(votes_q1).most_common(1)[0]
                q1_final = top_q1 if top_q1_cnt >= 2 else lead_tb["Q1"]
                if q1_final != "INC":
                    rec = {
                        "unit_id": u, "Q1": q1_final, "Q2": "", "Q3": "", "Q4": "",
                        "Q5": "", "Q5_4class": "", "has_irony": 0, "Q6": "", "themes": [],
                        "reconciled_by": f"{len(all_voters)}family_consensus",
                    }
                else:
                    inc_models = [m for m in all_voters if m.get("Q1") == "INC"]
                    def _vote_field(fld: str) -> str:
                        vals = [str(m.get(fld) or "") for m in inc_models if m.get(fld)]
                        if not vals:
                            return str(qa.get(fld) or qb.get(fld) or "")
                        cnt = Counter(vals)
                        top_v, top_c = cnt.most_common(1)[0]
                        if top_c >= 2:
                            return top_v
                        return str(lead_tb.get(fld) or top_v)
                    q5_v = _vote_field("Q5")
                    t_counts = Counter(t for m in inc_models for t in (m.get("themes") or []))
                    min_votes = 2
                    themes_v = [t for t in THEME_ENUM if t_counts[t] >= min_votes][:4]
                    if not themes_v:
                        themes_v = list(lead_tb.get("themes") or qa.get("themes") or qb.get("themes") or [])[:4]
                    rec = {
                        "unit_id": u,
                        "Q1": "INC",
                        "Q2": _vote_field("Q2"),
                        "Q3": _vote_field("Q3"),
                        "Q4": _vote_field("Q4"),
                        "Q5": q5_v,
                        "Q5_4class": "NEG" if q5_v == "NEG_IRONY" else q5_v,
                        "has_irony": 1 if q5_v == "NEG_IRONY" else 0,
                        "Q6": _vote_field("Q6") if u.startswith("CMT_") else "",
                        "themes": themes_v,
                        "reconciled_by": f"{len(all_voters)}family_consensus",
                    }
            else:
                rec = dict(qa)
                rec["reconciled_by"] = "concordant_primary"
            rf.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")

    summary = {
        "n_core_target": len(core_ids),
        "n_paired_evaluated": len(paired_ids),
        "n_both_INC": len(both_inc),
        "dimension_agreement": dim_agreement,
        "themes_mean_jaccard": round(sum(jaccards) / max(len(jaccards), 1), 4),
        "themes_any_overlap_rate": round(sum(1 for j in jaccards if j > 0) / max(len(jaccards), 1), 4),
        "per_theme_agreement": theme_iaa,
        "n_flagged_for_cloud_tiebreaker": len(tiebreak_units),
        "n_tiebreaker_resolved": n_tb_resolved,
        "reconciled_file": str(reconciled_path),
        "conflict_breakdown": dict(conflict_reasons),
        "tiebreaker_file": str(tb_out),
    }
    (args.out_dir / "cross_family_14278_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "per_theme_agreement"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
