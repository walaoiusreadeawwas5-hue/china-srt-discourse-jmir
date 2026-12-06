#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Master 100% Uniform Dual-Dense (`1C`) Pipeline for Human Resources for Health (BMC / Springer Nature):
  - Operational Panel (Zero-Waste Isomorphism, 3 Checkpoints across 2 ~30B Dense Families):
      1. Alibaba Qwen3.8-27B (`Q8_0`, Standard): Uniform primary coder across all 66,727 primary units (`INC = 43,838`; explicit residents `n = 4,366`).
      2. Google Gemma-4-31B-IT (`UD-Q6_K_XL`): Uniform cross-family coder across all 66,727 primary + 3,795 external units.
      3. Alibaba Qwen3.8-27B (`Q8_0`, Bounded Reasoning): Two-phase Horvitz-Thompson IPW (`n = 29,915`) & external (`N = 3,795`) coder.
  - Computes and verifies every number for Main Text, Tables 1-3, Figures 1-3, and Additional file 1 (Tables S1-S7 & Figure S1).
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import linear_sum_assignment
from scipy.special import expit
from scipy.stats import binomtest
from sklearn.cluster import MiniBatchKMeans

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
RC_DIR = HERE.parent
BUNDLE_DIR = RC_DIR / "colab_g4_bundle"
CKPT_DIR = BUNDLE_DIR / "outputs" / "checkpoints"
OUT_HRH = HERE / "outputs" / "hrh_1c"

sys.path.insert(0, str(BUNDLE_DIR))
sys.path.insert(0, str(HERE))

from eval_gold_480 import evaluate_subset, load_predictions_file  # noqa: E402
from schemas_and_prompts import aggregate_post_segments  # noqa: E402
from step1c_pure_human_gold480_evaluation import (  # noqa: E402
    SPLIT_CSV,
    UNITS_JSON,
    VERIFIED_ADJ_SRC,
    WYH_SRC,
    load_norm_coder,
    to_gt_units,
)
from step2_corpus_stats_and_models import (  # noqa: E402
    COPING_ORDER,
    THEMES_18,
    TRAINEE_4,
    _stage_bucket,
    collapse_q6_4class,
    fit_cluster_robust_logit,
    load_corpus_metadata,
    mantel_haenszel_or_by_strata,
)


def wilson_ci(k: int, n: int, z: float = 1.959964) -> List[float]:
    if n <= 0:
        return [0.0, 0.0, 0.0]
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    half = (z / den) * math.sqrt((p * (1.0 - p) / n) + (z * z / (4.0 * n * n)))
    return [round(p, 4), round(max(0.0, ctr - half), 4), round(min(1.0, ctr + half), 4)]


def nominal_kappa_ac1(a: List[str], b: List[str], cats: List[str]) -> Tuple[float, float, float]:
    n = len(a)
    if n == 0:
        return (0.0, 0.0, 0.0)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe_k = sum((ca[c] / n) * (cb[c] / n) for c in cats)
    kap = (po - pe_k) / (1.0 - pe_k) if pe_k < 1.0 else 1.0
    pi = [0.5 * (ca[c] + cb[c]) / n for c in cats]
    pe_ac1 = sum(p * (1.0 - p) for p in pi) / max(1, len(cats) - 1)
    ac1 = (po - pe_ac1) / (1.0 - pe_ac1) if pe_ac1 < 1.0 else 1.0
    return (round(po, 4), round(kap, 4), round(ac1, 4))


def bh_fdr(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    qvals = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        q = min(prev, pvals[idx] * m / (rank_rev + 1))
        qvals[idx] = q
        prev = q
    return [float(x) for x in qvals]


def build_design_matrix(
    df: pd.DataFrame, exposure_col: str = "is_zhuanshuo", include_stage: bool = True
) -> pd.DataFrame:
    base_covs = ["platform", "mod_group", "year_bkt"]
    if include_stage:
        base_covs.append("stage_bkt")
    cov_cols = [c for c in base_covs if c in df.columns and df[c].nunique() > 1]
    parts = [
        pd.Series(1.0, index=df.index, name="const"),
        df[[exposure_col, "log_chars"]].astype(np.float64),
    ]
    if cov_cols:
        X_cat = pd.get_dummies(df[cov_cols], drop_first=True, dtype=np.float64)
        keep_c = [c for c in X_cat.columns if 3 <= X_cat[c].sum() <= (len(df) - 3)]
        if keep_c:
            parts.append(X_cat[keep_c])
    return pd.concat(parts, axis=1)


def fit_cluster_modified_poisson_apr(
    df: pd.DataFrame,
    outcome_col: str,
    exposure_col: str = "is_zhuanshuo",
    cluster_col: str = "thread_cluster",
    include_stage: bool = True,
) -> Dict[str, Any]:
    y = df[outcome_col].to_numpy(dtype=np.float64)
    ex = df[exposure_col].to_numpy(dtype=np.float64)
    n1 = int(np.sum((ex == 1) & (y == 1)))
    n0 = int(np.sum((ex == 0) & (y == 1)))
    if n1 == 0 or n0 == 0 or (n1 + n0) < 6:
        # Haldane continuity-adjusted prevalence ratio fallback for ultra-sparse cells
        e1 = np.sum(ex == 1)
        e0 = np.sum(ex == 0)
        p1 = (n1 + 0.5) / (e1 + 1.0)
        p0 = (n0 + 0.5) / (e0 + 1.0)
        pr = p1 / p0
        se = math.sqrt((1.0 / (n1 + 0.5)) - (1.0 / (e1 + 1.0)) + (1.0 / (n0 + 0.5)) - (1.0 / (e0 + 1.0)))
        z = abs(math.log(pr)) / max(se, 1e-8)
        from scipy.stats import norm
        pval = float(2.0 * (1.0 - norm.cdf(z)))
        return {
            "pr": round(pr, 2),
            "ci_lo": round(math.exp(math.log(pr) - 1.959964 * se), 2),
            "ci_hi": round(math.exp(math.log(pr) + 1.959964 * se), 2),
            "p": round(pval, 6),
            "sparse_haldane": True,
        }
    X = build_design_matrix(df, exposure_col, include_stage=include_stage)
    groups = df[cluster_col].to_numpy()
    mod = sm.GLM(y, X, family=sm.families.Poisson())
    res = mod.fit(cov_type="cluster", cov_kwds={"groups": groups}, maxiter=100, disp=0)
    b = float(res.params[exposure_col])
    se = float(res.bse[exposure_col])
    p = float(res.pvalues[exposure_col])
    return {
        "pr": round(float(np.exp(b)), 2),
        "ci_lo": round(float(np.exp(b - 1.959964 * se)), 2),
        "ci_hi": round(float(np.exp(b + 1.959964 * se)), 2),
        "p": round(p, 6),
        "sparse_haldane": False,
    }


def fit_firth_logit_binary(
    df: pd.DataFrame, outcome_col: str, exposure_col: str = "is_zhuanshuo", max_iter: int = 80
) -> Dict[str, Any]:
    y = df[outcome_col].to_numpy(dtype=np.float64)
    X_df = build_design_matrix(df, exposure_col)
    X = X_df.to_numpy(dtype=np.float64)
    x_idx = list(X_df.columns).index(exposure_col)
    _, k = X.shape
    beta = np.zeros(k, dtype=np.float64)
    for _ in range(max_iter):
        pi = expit(X @ beta)
        w = np.clip(pi * (1.0 - pi), 1e-7, None)
        XW = X * np.sqrt(w)[:, None]
        info = XW.T @ XW + np.eye(k) * 1e-8
        inv_info = np.linalg.inv(info)
        h = np.sum((XW @ inv_info) * XW, axis=1)
        u_star = X.T @ (y - pi + h * (0.5 - pi))
        step = inv_info @ u_star
        beta_new = beta + 0.6 * step
        if np.max(np.abs(beta_new - beta)) < 1e-6:
            beta = beta_new
            break
        beta = beta_new
    pi = expit(X @ beta)
    w = np.clip(pi * (1.0 - pi), 1e-7, None)
    info = (X * w[:, None]).T @ X + np.eye(k) * 1e-8
    cov = np.linalg.inv(info)
    b = float(beta[x_idx])
    se = float(math.sqrt(max(1e-12, cov[x_idx, x_idx])))
    return {
        "or": round(math.exp(b), 2),
        "ci_lo": round(math.exp(b - 1.959964 * se), 2),
        "ci_hi": round(math.exp(b + 1.959964 * se), 2),
        "method": "firth_penalized_logit",
    }


def load_corpus_preds_from_files(posts_p: Path, segs_p: Path, cmts_p: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if posts_p.is_file():
        with open(posts_p, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    o = json.loads(ln)
                    uid = o.get("unit_id") or o.get("study_id")
                    rec = o.get("aggregated") or o.get("parsed") or o
                    if uid and rec.get("Q1"):
                        out[str(uid)] = rec
    elif segs_p.is_file():
        by_post: Dict[str, List[Dict[str, Any]]] = {}
        with open(segs_p, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    o = json.loads(ln)
                    pid = o.get("study_id") or str(o.get("unit_id", "")).split("#")[0]
                    rec = o.get("parsed") or o
                    if pid and rec.get("Q1"):
                        by_post.setdefault(str(pid), []).append(rec)
        for pid, segs in by_post.items():
            out[pid] = aggregate_post_segments(segs)
    if cmts_p.is_file():
        with open(cmts_p, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    o = json.loads(ln)
                    uid = o.get("unit_id") or o.get("study_id")
                    rec = o.get("parsed") or o
                    if uid and rec.get("Q1"):
                        out[str(uid)] = rec
    return out


def build_trainee_dataframe(meta_map: Dict[str, Dict[str, Any]], pred_map: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for sid, m in meta_map.items():
        p = pred_map.get(sid)
        if not p or p.get("Q1") != "INC":
            continue
        q2 = p.get("Q2", "")
        if q2 not in TRAINEE_4:
            continue
        q3 = p.get("Q3", "STAGE_UNKNOWN")
        q4 = p.get("Q4", "")
        q5 = p.get("Q5", "")
        has_ir = int(bool(p.get("has_irony", 0)) or q5 == "NEG_IRONY")
        th_set = set(p.get("themes") or [])
        d: Dict[str, Any] = {
            **m,
            "Q2": q2,
            "Q3_raw": q3,
            "stage_bkt": _stage_bucket(q3),
            "is_zhuanshuo": float(q2 == "ZHUANSHUO"),
            "n_themes": len([t for t in th_set if t != "T99"]),
            "VOICE_CRITIQUE": float(q4 == "VOICE_CRITIQUE"),
            "EXIT_ACTION": float(q4 == "EXIT_ACTION"),
            "ENDURE_PASSIVE": float(q4 == "ENDURE_PASSIVE"),
            "DEFENSIVE_COPE": float(q4 == "DEFENSIVE_COPE"),
            "INTEGRATE_SHARE": float(q4 == "INTEGRATE_SHARE"),
            "NEUTRAL_POLICY": float(q4 == "NEUTRAL_POLICY"),
            "NEG_IRONY": float(q5 == "NEG_IRONY" or has_ir == 1),
            "DIRECT_NEG": float(q5 == "NEG"),
        }
        for t in THEMES_18:
            d[t] = float(t in th_set)
        rows.append(d)
    return pd.DataFrame(rows)


def fmt_est(d: Dict[str, Any], key: str = "or", star_key: Optional[str] = None) -> str:
    v, lo, hi = d.get(key), d.get("ci_lo"), d.get("ci_hi")
    if v is None or lo is None or hi is None:
        return "—"
    star = "*" if (star_key and d.get(star_key)) else ""
    return f"{v:.2f} ({lo:.2f}–{hi:.2f}){star}"


def fmt_q(q: float) -> str:
    if q < 0.001:
        return "<.001"
    return f"{q:.3f}".lstrip("0")


def main() -> None:
    OUT_HRH.mkdir(parents=True, exist_ok=True)
    meta_map = load_corpus_metadata(RC_DIR)
    assert len(meta_map) == 66727

    # 1. Load 100% Uniform Pure Qwen3.8-27B (Standard) & Pure Gemma-4-31B-IT across all 66,727 primary units
    qwen_map = load_corpus_preds_from_files(
        CKPT_DIR / "FullCorpus66727_posts_1406.jsonl",
        CKPT_DIR / "FullCorpus66727_post_segments.jsonl",
        CKPT_DIR / "FullCorpus66727_comments.jsonl",
    )
    gemma_map = load_corpus_preds_from_files(
        CKPT_DIR / "M3_Core14278_posts_1406.jsonl",
        CKPT_DIR / "M3_Core14278_post_segments.jsonl",
        CKPT_DIR / "M3_Core14278_comments.jsonl",
    )
    gemma_map.update(
        load_corpus_preds_from_files(Path("/no"), Path("/no"), CKPT_DIR / "P2_M3_Gemma4_Rem52449_comments.jsonl")
    )
    assert len(qwen_map) == 66727 and len(gemma_map) == 66727

    # 2. Full 66,727 Uniform Cross-Family Agreement (`Qwen3.8-27B x Gemma-4-31B`) across Q1-Q6 + Themes
    ids_all = sorted(meta_map.keys())
    q1_cats = ["INC", "UNCERTAIN", "EX_PURE_TEACH", "EX_AD_PROMO", "EX_IRRELEVANT"]
    q2_cats = ["ZHUANSHUO", "SHEPEI", "WEIPEI", "PHD_GUIPEI", "PRE_MED", "SUPERVISOR_INST", "PUBLIC_OTHER", "UNSPECIFIED"]
    q3_cats = ["PRE", "EARLY_R1", "MID_R2", "LATE_R3_POST", "CROSS_SYSTEM", "STAGE_UNKNOWN"]
    q4_cats = ["EXIT_ACTION", "DEFENSIVE_COPE", "VOICE_CRITIQUE", "ENDURE_PASSIVE", "INTEGRATE_SHARE", "NEUTRAL_POLICY"]
    q5_cats = ["NEG", "NEG_IRONY", "MIXED", "NEUTRAL", "POS"]
    q6_4cats = ["ECHO_SOLIDARITY", "CONSTRUCTIVE_EXCHANGE", "DISSENT_CRITIQUE", "MEME_OR_STANDALONE"]

    po_q1, kap_q1, ac1_q1 = nominal_kappa_ac1([qwen_map[k]["Q1"] for k in ids_all], [gemma_map[k]["Q1"] for k in ids_all], q1_cats)
    po_q1b, kap_q1b, ac1_q1b = nominal_kappa_ac1(
        ["INC" if qwen_map[k]["Q1"] == "INC" else "NON" for k in ids_all],
        ["INC" if gemma_map[k]["Q1"] == "INC" else "NON" for k in ids_all],
        ["INC", "NON"],
    )
    both_inc_ids = [k for k in ids_all if qwen_map[k]["Q1"] == "INC" and gemma_map[k]["Q1"] == "INC"]
    po_q2, kap_q2, ac1_q2 = nominal_kappa_ac1([qwen_map[k].get("Q2", "") for k in both_inc_ids], [gemma_map[k].get("Q2", "") for k in both_inc_ids], q2_cats)
    po_q3, kap_q3, ac1_q3 = nominal_kappa_ac1([qwen_map[k].get("Q3", "") for k in both_inc_ids], [gemma_map[k].get("Q3", "") for k in both_inc_ids], q3_cats)
    po_q4, kap_q4, ac1_q4 = nominal_kappa_ac1([qwen_map[k].get("Q4", "") for k in both_inc_ids], [gemma_map[k].get("Q4", "") for k in both_inc_ids], q4_cats)
    po_q5, kap_q5, ac1_q5 = nominal_kappa_ac1([qwen_map[k].get("Q5", "") for k in both_inc_ids], [gemma_map[k].get("Q5", "") for k in both_inc_ids], q5_cats)
    both_cmt_ids = [k for k in both_inc_ids if k.startswith("CMT_")]
    po_q6, kap_q6, ac1_q6 = nominal_kappa_ac1(
        [collapse_q6_4class(qwen_map[k].get("Q6", "")) for k in both_cmt_ids],
        [collapse_q6_4class(gemma_map[k].get("Q6", "")) for k in both_cmt_ids],
        q6_4cats,
    )
    # Multi-label theme micro-F1 across both_inc_ids
    tp_th = fp_th = fn_th = 0
    for k in both_inc_ids:
        sa = set(t for t in (qwen_map[k].get("themes") or []) if t in THEMES_18)
        sb = set(t for t in (gemma_map[k].get("themes") or []) if t in THEMES_18)
        tp_th += len(sa & sb)
        fp_th += len(sb - sa)
        fn_th += len(sa - sb)
    theme_iaa_micro_f1 = round(2.0 * tp_th / max(1, 2 * tp_th + fp_th + fn_th), 4)

    both_exp_tr = [
        k for k in both_inc_ids if qwen_map[k].get("Q2") in TRAINEE_4 and gemma_map[k].get("Q2") in TRAINEE_4
    ]
    po_4tr = round(sum(qwen_map[k]["Q2"] == gemma_map[k]["Q2"] for k in both_exp_tr) / len(both_exp_tr), 4)
    po_2tr = round(sum((qwen_map[k]["Q2"] == "ZHUANSHUO") == (gemma_map[k]["Q2"] == "ZHUANSHUO") for k in both_exp_tr), 4) if False else round(
        sum((qwen_map[k]["Q2"] == "ZHUANSHUO") == (gemma_map[k]["Q2"] == "ZHUANSHUO") for k in both_exp_tr) / len(both_exp_tr), 4
    )

    iaa_66727_rows = [
        {"dim": "Q1 Gate (5c)", "n": len(ids_all), "po": po_q1, "gwet_ac1": ac1_q1, "cohen_kappa": kap_q1},
        {"dim": "Q2 Track (8c)", "n": len(both_inc_ids), "po": po_q2, "gwet_ac1": ac1_q2, "cohen_kappa": kap_q2},
        {"dim": "Q3 Stage (6c)", "n": len(both_inc_ids), "po": po_q3, "gwet_ac1": ac1_q3, "cohen_kappa": kap_q3},
        {"dim": "Q4 Coping (6c)", "n": len(both_inc_ids), "po": po_q4, "gwet_ac1": ac1_q4, "cohen_kappa": kap_q4},
        {"dim": "Q5 Affect (5c)", "n": len(both_inc_ids), "po": po_q5, "gwet_ac1": ac1_q5, "cohen_kappa": kap_q5},
        {"dim": "Q6 Stance (4c)", "n": len(both_cmt_ids), "po": po_q6, "gwet_ac1": ac1_q6, "cohen_kappa": kap_q6},
    ]
    with open(OUT_HRH / "fig2c_full66727_iaa.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(iaa_66727_rows[0].keys()))
        w.writeheader()
        w.writerows(iaa_66727_rows)

    full_iaa_summary = {
        "n_full_corpus": len(ids_all),
        "n_both_inc": len(both_inc_ids),
        "n_both_inc_comments": len(both_cmt_ids),
        "n_both_explicit_resident": len(both_exp_tr),
        "explicit_4track_po": po_4tr,
        "explicit_binary_zs_po": po_2tr,
        "themes_micro_f1_intermodel": theme_iaa_micro_f1,
        "Q1_binary": {"po": po_q1b, "kappa": kap_q1b, "ac1": ac1_q1b},
        "dimensions": iaa_66727_rows,
    }

    # 3. Benchmark (`n = 320` & `n = 480`), Modality Post-Stratification & Crisis McNemar for the 3 Checkpoints
    units_raw = json.loads(UNITS_JSON.read_text(encoding="utf-8"))
    base_units = units_raw["units"] if isinstance(units_raw, dict) and "units" in units_raw else units_raw
    split_map, stratum_map = {}, {}
    with open(SPLIT_CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            gid = r["gold_unit_id"].strip()
            split_map[gid] = r["split"].strip()
            stratum_map[gid] = r.get("modality_stratum", "").strip()
    for u in base_units:
        u["split"] = split_map[u["unit_id"]]
        u["modality_stratum"] = stratum_map.get(u["unit_id"], "")
    nw = load_norm_coder(WYH_SRC)
    n_adj = load_norm_coder(VERIFIED_ADJ_SRC)
    merged_human = {uid: (n_adj[uid] if split_map.get(uid) == "TEST_320_LOCKED" and uid in n_adj else nw[uid]) for uid in nw}
    gt_all = to_gt_units(base_units, merged_human)
    gt_lookup = {u["unit_id"]: u for u in gt_all}
    gt_test = [u for u in gt_all if u["split"] == "TEST_320_LOCKED"]

    pm_std = load_predictions_file(CKPT_DIR / "M2_Q8_nothink_gold480.jsonl", gt_lookup)
    pm_thk = load_predictions_file(CKPT_DIR / "M2_Q8_think_gold480.jsonl", gt_lookup)
    pm_g4 = load_predictions_file(CKPT_DIR / "M3_Gemma4_31B_gold480.jsonl", gt_lookup)

    # Pooled Rogan-Gladen for Pure Qwen3.8 (`43,838 / 66,727`)
    n_qwen_inc = sum(1 for v in qwen_map.values() if v.get("Q1") == "INC")
    p_obs_qwen = n_qwen_inc / 66727.0
    inc_gt_t = [u for u in gt_test if u["final_gold"]["Q1"] == "INC"]
    non_gt_t = [u for u in gt_test if u["final_gold"]["Q1"] != "INC"]
    tp_g = sum(1 for u in inc_gt_t if pm_std.get(u["unit_id"], {}).get("Q1") == "INC")
    tn_g = sum(1 for u in non_gt_t if pm_std.get(u["unit_id"], {}).get("Q1") != "INC")
    se_g = tp_g / len(inc_gt_t)
    sp_g = tn_g / len(non_gt_t)
    p_rg_pooled = (p_obs_qwen + sp_g - 1.0) / (se_g + sp_g - 1.0)
    rng = np.random.default_rng(20261207)
    rg_boots = []
    for _ in range(2000):
        idx = rng.integers(0, len(gt_test), size=len(gt_test))
        su = [gt_test[i] for i in idx]
        ig = [u for u in su if u["final_gold"]["Q1"] == "INC"]
        ng = [u for u in su if u["final_gold"]["Q1"] != "INC"]
        if ig and ng:
            seb = sum(1 for u in ig if pm_std.get(u["unit_id"], {}).get("Q1") == "INC") / len(ig)
            spb = sum(1 for u in ng if pm_std.get(u["unit_id"], {}).get("Q1") != "INC") / len(ng)
            pb = rng.binomial(66727, p_obs_qwen) / 66727.0
            if seb + spb > 1.05:
                rg_boots.append(float(np.clip((pb + spb - 1.0) / (seb + spb - 1.0), 0.0, 1.0)))

    # Modality Post-Stratification on Pure Qwen3.8 observed modality rates
    mod_totals = {"Essay": 825, "Video": 581, "Comment": 65321}
    mod_obs_qwen = {
        "Essay": sum(1 for k, m in meta_map.items() if m["modality"] == "Zhihu_Longform" and qwen_map[k]["Q1"] == "INC") / 825.0,
        "Video": sum(1 for k, m in meta_map.items() if m["modality"] == "Video_Narrative" and qwen_map[k]["Q1"] == "INC") / 581.0,
        "Comment": sum(1 for k, m in meta_map.items() if m["modality"].startswith("Comment_") and qwen_map[k]["Q1"] == "INC") / 65321.0,
    }

    def _mod_bkt(u: Dict[str, Any]) -> str:
        ms = u.get("modality_stratum", "")
        if "长文" in ms or ms.startswith("3_"):
            return "Essay"
        if "视频" in ms or ms.startswith(("1_", "2_")):
            return "Video"
        return "Comment"

    by_mod_test: Dict[str, List[Dict[str, Any]]] = {"Essay": [], "Video": [], "Comment": []}
    for u in gt_test:
        by_mod_test[_mod_bkt(u)].append(u)

    def _post_strat_checkpoint(pmap: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        w_acc = w_ac1 = w_th = w_rg_num = 0.0
        by_m = {}
        for mk, sub_u in by_mod_test.items():
            ev_m = evaluate_subset(sub_u, pmap)
            wm = mod_totals[mk] / 66727.0
            gi = [u for u in sub_u if u["final_gold"]["Q1"] == "INC"]
            gn = [u for u in sub_u if u["final_gold"]["Q1"] != "INC"]
            sem = sum(1 for u in gi if pmap.get(u["unit_id"], {}).get("Q1") == "INC") / len(gi)
            spm = sum(1 for u in gn if pmap.get(u["unit_id"], {}).get("Q1") != "INC") / len(gn)
            p_om = mod_obs_qwen[mk]
            rgm = float(np.clip((p_om + spm - 1.0) / (sem + spm - 1.0), 0.0, 1.0)) if (sem + spm > 1.05) else p_om
            by_m[mk] = {
                "n_test": len(sub_u),
                "n_test_inc": len(gi),
                "n_test_noninc": len(gn),
                "gate_acc": round(ev_m["Q1_gate_5class"]["accuracy"], 4),
                "gate_ac1": round(ev_m["Q1_gate_5class"]["gwet_ac1"], 4),
                "theme_micro_f1": round(ev_m["themes_multilabel"]["micro_f1"], 4),
                "binary_se": round(sem, 4),
                "binary_sp": round(spm, 4),
                "rogan_gladen_inc_rate": round(rgm, 4),
            }
            w_acc += wm * ev_m["Q1_gate_5class"]["accuracy"]
            w_ac1 += wm * ev_m["Q1_gate_5class"]["gwet_ac1"]
            w_th += wm * ev_m["themes_multilabel"]["micro_f1"]
            w_rg_num += mod_totals[mk] * rgm

        b_ac1, b_th, b_rg = [], [], []
        for _ in range(1000):
            ac1_i = th_i = rg_i = 0.0
            for mk, sub_u in by_mod_test.items():
                wm = mod_totals[mk] / 66727.0
                idx = rng.integers(0, len(sub_u), size=len(sub_u))
                sb = [sub_u[i] for i in idx]
                evb = evaluate_subset(sb, pmap)
                ac1_i += wm * evb["Q1_gate_5class"]["gwet_ac1"]
                th_i += wm * evb["themes_multilabel"]["micro_f1"]
                gi = [u for u in sb if u["final_gold"]["Q1"] == "INC"]
                gn = [u for u in sb if u["final_gold"]["Q1"] != "INC"]
                seb = sum(1 for u in gi if pmap.get(u["unit_id"], {}).get("Q1") == "INC") / max(1, len(gi))
                spb = sum(1 for u in gn if pmap.get(u["unit_id"], {}).get("Q1") != "INC") / max(1, len(gn))
                pob = rng.binomial(mod_totals[mk], mod_obs_qwen[mk]) / mod_totals[mk]
                rgb = float(np.clip((pob + spb - 1.0) / (seb + spb - 1.0), 0.0, 1.0)) if (seb + spb > 1.05) else pob
                rg_i += mod_totals[mk] * rgb
            b_ac1.append(ac1_i)
            b_th.append(th_i)
            b_rg.append(rg_i / 66727.0)

        return {
            "by_modality": by_m,
            "weighted_gate_acc": round(w_acc, 4),
            "weighted_gate_ac1": round(w_ac1, 4),
            "weighted_gate_ac1_95ci": [round(float(np.percentile(b_ac1, 2.5)), 4), round(float(np.percentile(b_ac1, 97.5)), 4)],
            "weighted_theme_micro_f1": round(w_th, 4),
            "weighted_theme_micro_f1_95ci": [round(float(np.percentile(b_th, 2.5)), 4), round(float(np.percentile(b_th, 97.5)), 4)],
            "modality_stratified_rg": round(w_rg_num / 66727.0, 4),
            "modality_stratified_rg_95ci": [round(float(np.percentile(b_rg, 2.5)), 4), round(float(np.percentile(b_rg, 97.5)), 4)],
        }

    post_strat_3 = {
        "M2_Q8_nothink": _post_strat_checkpoint(pm_std),
        "M2_Q8_think": _post_strat_checkpoint(pm_thk),
        "M3_Gemma4_31B": _post_strat_checkpoint(pm_g4),
        "pooled_qwen38_rogan_gladen": {
            "n_inc": n_qwen_inc,
            "observed_pct": round(100.0 * p_obs_qwen, 2),
            "test320_se_wilson95": wilson_ci(tp_g, len(inc_gt_t)),
            "test320_sp_wilson95": wilson_ci(tn_g, len(non_gt_t)),
            "pooled_rg_pct": round(100.0 * p_rg_pooled, 2),
            "pooled_rg_95ci_pct": [round(100.0 * float(np.percentile(rg_boots, 2.5)), 2), round(100.0 * float(np.percentile(rg_boots, 97.5)), 2)],
        },
    }

    # Paired bootstrap deltas across the 3 checkpoints (`M2_Q8_think`, `M2_Q8_nothink`, `M3_Gemma4_31B`)
    pairs_3 = [("M2_Q8_think", "M2_Q8_nothink"), ("M2_Q8_think", "M3_Gemma4_31B"), ("M3_Gemma4_31B", "M2_Q8_nothink")]
    pm_dict3 = {"M2_Q8_think": pm_thk, "M2_Q8_nothink": pm_std, "M3_Gemma4_31B": pm_g4}
    p_del = {f"{a}_minus_{b}": {"comp": [], "th": [], "ac1": []} for a, b in pairs_3}
    for _ in range(1000):
        idx = rng.integers(0, len(gt_test), size=len(gt_test))
        su = [gt_test[i] for i in idx]
        evs = {k: evaluate_subset(su, pm_dict3[k]) for k in pm_dict3}
        for a, b in pairs_3:
            key = f"{a}_minus_{b}"
            p_del[key]["comp"].append(evs[a]["composite_selection_score"] - evs[b]["composite_selection_score"])
            p_del[key]["th"].append(evs[a]["themes_multilabel"]["micro_f1"] - evs[b]["themes_multilabel"]["micro_f1"])
            p_del[key]["ac1"].append(evs[a]["Q1_gate_5class"]["gwet_ac1"] - evs[b]["Q1_gate_5class"]["gwet_ac1"])
    paired_3_summary = {
        k: {
            m: [round(float(np.mean(v[m])), 4), round(float(np.percentile(v[m], 2.5)), 4), round(float(np.percentile(v[m], 97.5)), 4)]
            for m in ("comp", "th", "ac1")
        }
        for k, v in p_del.items()
    }

    # Exact Crisis McNemar across the 3 checkpoints on `n = 37` unique primary-corpus crisis units
    s2_37_ids = {sid for sid, m in meta_map.items() if m["sensitivity_level"].startswith("S2_")}

    def _load_s2_inc_set(fn: str) -> set:
        p = CKPT_DIR / fn
        kept = set()
        if p.is_file():
            with open(p, encoding="utf-8") as f:
                for ln in f:
                    if ln.strip():
                        o = json.loads(ln)
                        uid = str(o.get("unit_id") or o.get("study_id") or "").split("#")[0]
                        rec = o.get("parsed") or o
                        if uid in s2_37_ids and rec.get("Q1") == "INC":
                            kept.add(uid)
        return kept

    s2_std = _load_s2_inc_set("M2_Q8_nothink_S2_41.jsonl")
    s2_thk = _load_s2_inc_set("M2_Q8_think_S2_41.jsonl")
    s2_g4 = _load_s2_inc_set("M3_Gemma4_31B_S2_41.jsonl")

    def _mcnemar_exact(sa: set, sb: set) -> float:
        b01 = len(sa - sb)
        b10 = len(sb - sa)
        if b01 + b10 == 0:
            return 1.0
        return round(float(binomtest(b01, b01 + b10, 0.5).pvalue), 5)

    crisis_3_summary = {
        "n_unique_s2": len(s2_37_ids),
        "M2_Q8_nothink_kept": [len(s2_std), round(100.0 * len(s2_std) / len(s2_37_ids), 1)],
        "M2_Q8_think_kept": [len(s2_thk), round(100.0 * len(s2_thk) / len(s2_37_ids), 1)],
        "M3_Gemma4_31B_kept": [len(s2_g4), round(100.0 * len(s2_g4) / len(s2_37_ids), 1)],
        "mcnemar_gemma4_vs_std_p": _mcnemar_exact(s2_g4, s2_std),
        "mcnemar_gemma4_vs_think_p": _mcnemar_exact(s2_g4, s2_thk),
        "mcnemar_std_vs_think_p": _mcnemar_exact(s2_std, s2_thk),
        "corpus_production_qwen38_s2_inc": sum(1 for sid in s2_37_ids if qwen_map[sid]["Q1"] == "INC"),
        "corpus_production_gemma4_s2_inc": sum(1 for sid in s2_37_ids if gemma_map[sid]["Q1"] == "INC"),
    }

    # Save CSV for R Figure 2b (Modality-Weighted vs Unweighted + Crisis Retention across the 3 Checkpoints + Human IRR)
    eval_flat = HERE / "outputs" / "manuscript_tables" / "gold_480_eval_reports" / "gold_480_leaderboard_flat.csv"
    df_ev_all = pd.read_csv(eval_flat)
    df_ev_sub = df_ev_all[
        df_ev_all["model_run"].isin(["Dual_Clinician_Blind_IRR", "M2_Q8_think", "M2_Q8_nothink", "M3_Gemma4_31B"])
    ].copy()
    df_ev_sub.to_csv(OUT_HRH / "fig2a_benchmark_3models.csv", index=False, encoding="utf-8-sig")

    fig2b_rows = []
    for mk, lbl, s2_k in [
        ("M2_Q8_nothink", "Qwen3.8-27B (Standard)", len(s2_std)),
        ("M2_Q8_think", "Qwen3.8-27B (Reasoning)", len(s2_thk)),
        ("M3_Gemma4_31B", "Gemma-4-31B-IT", len(s2_g4)),
    ]:
        r_unw = df_ev_sub[(df_ev_sub["model_run"] == mk) & (df_ev_sub["split"] == "TEST_320_LOCKED")].iloc[0]
        ps = post_strat_3[mk]
        fig2b_rows.append(
            {
                "model_run": mk,
                "label": lbl,
                "unweighted_gate_ac1": round(float(r_unw["Q1_gwet_ac1"]), 4),
                "weighted_gate_ac1": ps["weighted_gate_ac1"],
                "weighted_gate_ac1_lo": ps["weighted_gate_ac1_95ci"][0],
                "weighted_gate_ac1_hi": ps["weighted_gate_ac1_95ci"][1],
                "unweighted_theme_f1": round(float(r_unw["themes_micro_f1"]), 4),
                "weighted_theme_f1": ps["weighted_theme_micro_f1"],
                "weighted_theme_f1_lo": ps["weighted_theme_micro_f1_95ci"][0],
                "weighted_theme_f1_hi": ps["weighted_theme_micro_f1_95ci"][1],
                "s2_kept": s2_k,
                "s2_total": 37,
                "s2_pct": round(100.0 * s2_k / 37.0, 1),
                "s2_lo_pct": round(100.0 * wilson_ci(s2_k, 37)[1], 1),
                "s2_hi_pct": round(100.0 * wilson_ci(s2_k, 37)[2], 1),
            }
        )
    pd.DataFrame(fig2b_rows).to_csv(OUT_HRH / "fig2b_modality_and_crisis.csv", index=False, encoding="utf-8-sig")

    # 4. Pure Uniform `1C` Workforce Regression Suite (`n = 4,366`: 2,824 Master's, 888 Social, 351 Sponsored, 303 Doctoral)
    df_q = build_trainee_dataframe(meta_map, qwen_map)
    df_g = build_trainee_dataframe(meta_map, gemma_map)
    # Split exposure-outcome (`Gemma-4 Q2 -> Qwen3.8 Y` on units where both INC and Gemma-4 Q2 in TRAINEE_4)
    split_map_preds = {}
    for sid in both_inc_ids:
        if gemma_map[sid].get("Q2") in TRAINEE_4:
            rec_sp = dict(qwen_map[sid])
            rec_sp["Q2"] = gemma_map[sid]["Q2"]
            split_map_preds[sid] = rec_sp
    df_split = build_trainee_dataframe(meta_map, split_map_preds)
    # Dual-concordant (`Qwen3.8 Q2 == Gemma-4 Q2` in TRAINEE_4)
    conc_ids = {sid for sid in both_exp_tr if qwen_map[sid]["Q2"] == gemma_map[sid]["Q2"]}
    df_conc = df_q[df_q["study_id"].isin(conc_ids)].copy()

    # Subsets on Pure Qwen3.8 (`df_q`)
    df_non_bili = df_q[df_q["platform"] != "B站"].copy()
    df_rich = df_q[df_q["mod_group"] != "Comment_TierB"].copy()
    df_nonsat = df_q[df_q["n_themes"] <= 3].copy()

    all_26 = list(THEMES_18) + [
        "EXIT_ACTION", "DEFENSIVE_COPE", "VOICE_CRITIQUE",
        "ENDURE_PASSIVE", "INTEGRATE_SHARE", "NEUTRAL_POLICY",
        "DIRECT_NEG", "NEG_IRONY",
    ]
    focal_14 = [
        "T02", "T04", "T11", "T06", "T09", "T12",
        "T01", "T03", "T13", "T14", "T18",
        "VOICE_CRITIQUE", "EXIT_ACTION", "NEG_IRONY",
    ]

    raw_apr_list, raw_aor_list = [], []
    p_apr_26, p_aor_26 = [], []
    for code in all_26:
        d_apr = fit_cluster_modified_poisson_apr(df_q, code)
        d_aor = fit_cluster_robust_logit(df_q, code, cluster_col="thread_cluster")
        raw_apr_list.append(d_apr)
        raw_aor_list.append(d_aor)
        p_apr_26.append(float(d_apr["p"]))
        p_aor_26.append(float(d_aor["p"]))
    q_apr_26 = bh_fdr(p_apr_26)
    q_aor_26 = bh_fdr(p_aor_26)

    # Load `step2` outputs from `OUT_HRH` if ready, or compute inline backfill/1-per-author/R1-R3/IPW
    # Compute inline so zero dependency race!
    df_1auth = df_q.sort_values("char_len", ascending=False).drop_duplicates("anon_author_id").copy()
    df_r13 = df_q[df_q["Q3_raw"].isin(["EARLY_R1", "MID_R2", "LATE_R3_POST"])].copy()
    th_counts_all = Counter(m["thread_cluster"] for m in meta_map.values())
    n_th_tot = len(th_counts_all)
    top1pct_n = max(1, int(round(0.01 * n_th_tot)))
    top1pct_ths = {t for t, _ in th_counts_all.most_common(top1pct_n)}
    df_noviral = df_q[~df_q["thread_cluster"].isin(top1pct_ths)].copy()

    # Same-Author Backfill (overall & same-year) on Pure Qwen3.8 (`43,838` INC)
    inc_q_rows = [
        {**meta_map[sid], **qwen_map[sid], "stage_bkt": _stage_bucket(qwen_map[sid].get("Q3"))}
        for sid in ids_all if qwen_map[sid]["Q1"] == "INC"
    ]
    usr_tr: Dict[str, Counter] = defaultdict(Counter)
    usr_yr_tr: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    for r in inc_q_rows:
        if r["has_real_usr"] and r.get("Q2") in TRAINEE_4:
            usr_tr[r["anon_author_id"]][r["Q2"]] += 1
            if r.get("year_bkt") != "UNK":
                usr_yr_tr[(r["anon_author_id"], r["year_bkt"])][r["Q2"]] += 1
    unambig_usr = {u: next(iter(c.keys())) for u, c in usr_tr.items() if len(c) == 1}
    n_conflict_usr = sum(1 for c in usr_tr.values() if len(c) > 1)
    unambig_usr_yr = {k: next(iter(c.keys())) for k, c in usr_yr_tr.items() if len(c) == 1}

    bf_map_preds = {}
    bf_yr_preds = {}
    n_bf_added = 0
    n_bf_yr_added = 0
    for r in inc_q_rows:
        sid = r["study_id"]
        q2o = r.get("Q2", "")
        if q2o in TRAINEE_4:
            bf_map_preds[sid] = qwen_map[sid]
            bf_yr_preds[sid] = qwen_map[sid]
        elif q2o == "UNSPECIFIED" and r["has_real_usr"]:
            if r["anon_author_id"] in unambig_usr:
                rec_b = dict(qwen_map[sid])
                rec_b["Q2"] = unambig_usr[r["anon_author_id"]]
                bf_map_preds[sid] = rec_b
                n_bf_added += 1
            if (r["anon_author_id"], r.get("year_bkt", "UNK")) in unambig_usr_yr:
                rec_by = dict(qwen_map[sid])
                rec_by["Q2"] = unambig_usr_yr[(r["anon_author_id"], r["year_bkt"])]
                bf_yr_preds[sid] = rec_by
                n_bf_yr_added += 1
    df_bf = build_trainee_dataframe(meta_map, bf_map_preds)
    df_bf_yr = build_trainee_dataframe(meta_map, bf_yr_preds)

    # Disclosure Propensity IPW on Pure Qwen3.8
    elig_d = [r for r in inc_q_rows if r.get("Q2") in (*TRAINEE_4, "UNSPECIFIED")]
    df_elig = pd.DataFrame(elig_d)
    df_elig["disc"] = df_elig["Q2"].isin(TRAINEE_4).astype(np.float64)
    df_elig["log_eng"] = np.log1p(np.maximum(0.0, df_elig["engagement"].to_numpy(dtype=np.float64)))
    X_disc = pd.concat(
        [
            pd.Series(1.0, index=df_elig.index, name="const"),
            df_elig[["log_chars", "log_eng"]].astype(np.float64),
            pd.get_dummies(df_elig[["platform", "mod_group", "year_bkt", "stage_bkt"]], drop_first=True, dtype=np.float64),
        ],
        axis=1,
    )
    res_disc = sm.GLM(df_elig["disc"], X_disc, family=sm.families.Binomial()).fit(maxiter=80, disp=0)
    p_hat = np.clip(res_disc.predict(X_disc).to_numpy(dtype=np.float64), 0.02, 0.98)
    p_marg = float(df_elig["disc"].mean())
    w_stab = np.clip(p_marg / p_hat, 0.2, 10.0)
    disc_w_map = dict(zip(df_elig["study_id"], w_stab))
    df_q["disc_ipw"] = df_q["study_id"].map(disc_w_map).fillna(1.0)

    # Two-Phase Horvitz-Thompson IPW (`n = 29,915`) & 4-way Decomposition
    ipw_man = json.loads((HERE / "outputs" / "manuscript_tables" / "stage5_two_phase_ipw_manifest.json").read_text(encoding="utf-8"))
    nocue_ids = set(ipw_man.get("nocue_sampled_unit_ids") or [])
    nocue_w = ipw_man.get("ipw_weights_nocue_by_platform") or {}
    p1_map: Dict[str, Dict[str, Any]] = {}
    for fn in ("P1_M2_Q8_think_posts_1406.jsonl", "P1_M2_Q8_think_comments.jsonl"):
        fp = CKPT_DIR / fn
        if fp.is_file():
            with open(fp, encoding="utf-8") as f:
                for ln in f:
                    if ln.strip():
                        o = json.loads(ln)
                        if o.get("Q1"):
                            p1_map[o["unit_id"]] = o
    df_p1_think = build_trainee_dataframe(meta_map, p1_map)
    df_p1_think["ht_ipw"] = [float(nocue_w.get(r["platform"], 1.0)) if r["study_id"] in nocue_ids else 1.0 for _, r in df_p1_think.iterrows()]
    qwen_sub29 = {sid: qwen_map[sid] for sid in p1_map if sid in qwen_map}
    df_p1_std = build_trainee_dataframe(meta_map, qwen_sub29)
    df_p1_std["ht_ipw"] = [float(nocue_w.get(r["platform"], 1.0)) if r["study_id"] in nocue_ids else 1.0 for _, r in df_p1_std.iterrows()]

    table2_main_rows = []
    table_s6_rows = []
    forest_fig3a_rows = []

    for idx_c, code in enumerate(all_26):
        d_apr = raw_apr_list[idx_c]
        d_aor = raw_aor_list[idx_c]
        q_apr = q_apr_26[idx_c]
        q_aor = q_aor_26[idx_c]

        zs_sub = df_q[df_q["Q2"] == "ZHUANSHUO"]
        ot_sub = df_q[df_q["Q2"] != "ZHUANSHUO"]
        sp_sub = df_q[df_q["Q2"] == "SHEPEI"]
        wp_sub = df_q[df_q["Q2"] == "WEIPEI"]
        ph_sub = df_q[df_q["Q2"] == "PHD_GUIPEI"]

        mh_d = mantel_haenszel_or_by_strata(
            df_q.to_dict("records"),
            lambda r: bool(r["is_zhuanshuo"]),
            lambda r: bool(r[code]),
            lambda r: f"{r['platform']}||{r['len_stratum']}",
        )

        def _pair_apr_aor(ref_tr: str) -> Tuple[str, str]:
            sub_p = df_q[df_q["Q2"].isin(["ZHUANSHUO", ref_tr])].copy()
            ev_ref = int(sub_p[sub_p["Q2"] == ref_tr][code].sum())
            ev_zs = int(sub_p[sub_p["Q2"] == "ZHUANSHUO"][code].sum())
            apr_p = fit_cluster_modified_poisson_apr(sub_p, code)
            apr_s = fmt_est(apr_p, "pr", "sparse_haldane")
            if min(ev_ref, ev_zs) < 5:
                fd = fit_firth_logit_binary(sub_p, code)
                aor_s = f"{fd['or']:.2f} ({fd['ci_lo']:.2f}–{fd['ci_hi']:.2f})*"
            else:
                aor_p = fit_cluster_robust_logit(sub_p, code, cluster_col="thread_cluster")
                aor_s = fmt_est(aor_p, "or")
            return apr_s, aor_s

        apr_sp, aor_sp = _pair_apr_aor("SHEPEI")
        apr_wp, aor_wp = _pair_apr_aor("WEIPEI")
        apr_ph, aor_ph = _pair_apr_aor("PHD_GUIPEI")

        # Sensitivity models
        s_1au = fmt_est(fit_cluster_robust_logit(df_1auth, code, cluster_col="thread_cluster"), "or")
        s_r13 = fmt_est(fit_cluster_robust_logit(df_r13, code, cluster_col="thread_cluster"), "or")
        s_nov = fmt_est(fit_cluster_robust_logit(df_noviral, code, cluster_col="thread_cluster"), "or")
        s_bf = fmt_est(fit_cluster_robust_logit(df_bf, code, cluster_col="thread_cluster"), "or")
        s_dipw = fmt_est(fit_cluster_robust_logit(df_q, code, cluster_col="thread_cluster", weight_col="disc_ipw"), "or")
        s_2ipw = fmt_est(fit_cluster_robust_logit(df_p1_think, code, cluster_col="thread_cluster", weight_col="ht_ipw"), "or")

        # Non-Bilibili & Rich Long-Form
        ev_nb = min(int(df_non_bili[df_non_bili["is_zhuanshuo"] == 1][code].sum()), int(df_non_bili[df_non_bili["is_zhuanshuo"] == 0][code].sum()))
        if ev_nb < 5:
            fd_nb = fit_firth_logit_binary(df_non_bili, code)
            s_nb = f"{fd_nb['or']:.2f} ({fd_nb['ci_lo']:.2f}–{fd_nb['ci_hi']:.2f})*"
        else:
            s_nb = fmt_est(fit_cluster_robust_logit(df_non_bili, code, cluster_col="thread_cluster"), "or")
        s_rich = fmt_est(fit_cluster_robust_logit(df_rich, code, cluster_col="thread_cluster"), "or")
        s_nsat = fmt_est(fit_cluster_robust_logit(df_nonsat, code, cluster_col="thread_cluster"), "or")

        # Cross-family uniform multivariable GLM (`Pure Gemma-4`, `Split Gemma-Q2->Qwen-Y`, `Dual-Concordant`)
        s_pg4 = fmt_est(fit_cluster_robust_logit(df_g, code, cluster_col="thread_cluster"), "or")
        s_pg4_nostage = fmt_est(fit_cluster_robust_logit(df_g, code, cluster_col="thread_cluster", include_stage=False), "or")
        s_spl = fmt_est(fit_cluster_robust_logit(df_split, code, cluster_col="thread_cluster"), "or")
        s_cnc = fmt_est(fit_cluster_robust_logit(df_conc, code, cluster_col="thread_cluster"), "or")

        row_full = {
            "code": code,
            "zs_n": int(zs_sub[code].sum()),
            "zs_tot": len(zs_sub),
            "zs_pct": f"{100.0*zs_sub[code].mean():.1f}%",
            "zs_n_pct": f"{int(zs_sub[code].sum()):,}/{len(zs_sub):,} ({100.0*zs_sub[code].mean():.1f}%)",
            "other_n": int(ot_sub[code].sum()),
            "other_tot": len(ot_sub),
            "other_pct": f"{100.0*ot_sub[code].mean():.1f}%",
            "other_n_pct": f"{int(ot_sub[code].sum()):,}/{len(ot_sub):,} ({100.0*ot_sub[code].mean():.1f}%)",
            "shepei_n_pct": f"{int(sp_sub[code].sum()):,}/{len(sp_sub):,} ({100.0*sp_sub[code].mean():.1f}%)",
            "shepei_pct": f"{100.0*sp_sub[code].mean():.1f}%",
            "weipei_n_pct": f"{int(wp_sub[code].sum()):,}/{len(wp_sub):,} ({100.0*wp_sub[code].mean():.1f}%)",
            "weipei_pct": f"{100.0*wp_sub[code].mean():.1f}%",
            "phd_n_pct": f"{int(ph_sub[code].sum()):,}/{len(ph_sub):,} ({100.0*ph_sub[code].mean():.1f}%)",
            "phd_pct": f"{100.0*ph_sub[code].mean():.1f}%",
            "diff_pp": round(100.0 * (zs_sub[code].mean() - ot_sub[code].mean()), 1),
            "apr_num": d_apr["pr"],
            "apr_lo": d_apr["ci_lo"],
            "apr_hi": d_apr["ci_hi"],
            "apr_fdr_q_num": round(q_apr, 6),
            "apr_fdr_q": fmt_q(q_apr),
            "cluster_aPR": fmt_est(d_apr, "pr"),
            "aor_num": d_aor["or"],
            "aor_lo": d_aor["ci_lo"],
            "aor_hi": d_aor["ci_hi"],
            "aor_fdr_q": fmt_q(q_aor),
            "cluster_aOR": fmt_est(d_aor, "or"),
            "mh_OR": f"{mh_d['adjusted_or']:.2f} ({mh_d['ci95_low']:.2f}–{mh_d['ci95_high']:.2f})" if mh_d["adjusted_or"] else "—",
            "vs_SHEPEI_aPR": apr_sp,
            "vs_WEIPEI_aPR": apr_wp,
            "vs_PHD_aPR": apr_ph,
            "vs_SHEPEI_aOR": aor_sp,
            "vs_WEIPEI_aOR": aor_wp,
            "vs_PHD_aOR": aor_ph,
            "one_per_author_aOR": s_1au,
            "r1_r3_only_aOR": s_r13,
            "no_top1pct_threads_aOR": s_nov,
            "author_backfill_aOR": s_bf,
            "disclosure_ipw_aOR": s_dipw,
            "two_phase_ipw_aOR": s_2ipw,
            "non_bilibili_aOR": s_nb,
            "rich_longform_aOR": s_rich,
            "nonsat_le3_aOR": s_nsat,
            "pure_gemma4_aOR": s_pg4,
            "pure_gemma4_nostage_aOR": s_pg4_nostage,
            "split_gemmaQ2_qwenY_aOR": s_spl,
            "dual_concordant_aOR": s_cnc,
        }
        table_s6_rows.append(row_full)
        if code in focal_14:
            table2_main_rows.append(row_full)
            forest_fig3a_rows.append(row_full)

    pd.DataFrame(table2_main_rows).to_csv(OUT_HRH / "table2_hrh_main_14constructs.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(table_s6_rows).to_csv(OUT_HRH / "table_s6_hrh_all26_suite.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(forest_fig3a_rows).to_csv(OUT_HRH / "fig3a_hrh_forest_apr_aor.csv", index=False, encoding="utf-8-sig")

    # 5. Same-Year Backfill, 2-Phase Decomposition, Lexical Marker Audit & Stage Table on Pure Qwen3.8
    same_yr_summary = {
        "n_same_year_total": len(df_bf_yr),
        "n_same_year_added": n_bf_yr_added,
        "T02_aOR": fmt_est(fit_cluster_robust_logit(df_bf_yr, "T02", cluster_col="thread_cluster"), "or"),
        "T11_aOR": fmt_est(fit_cluster_robust_logit(df_bf_yr, "T11", cluster_col="thread_cluster"), "or"),
        "T13_aOR": fmt_est(fit_cluster_robust_logit(df_bf_yr, "T13", cluster_col="thread_cluster"), "or"),
        "T18_aOR": fmt_est(fit_cluster_robust_logit(df_bf_yr, "T18", cluster_col="thread_cluster"), "or"),
    }
    decomp_29k = {}
    for c_d in ("T01", "T02", "T11", "T13", "T18"):
        decomp_29k[c_d] = {
            "std_unw": fmt_est(fit_cluster_robust_logit(df_p1_std, c_d, cluster_col="thread_cluster"), "or"),
            "std_ipw": fmt_est(fit_cluster_robust_logit(df_p1_std, c_d, cluster_col="thread_cluster", weight_col="ht_ipw"), "or"),
            "thk_unw": fmt_est(fit_cluster_robust_logit(df_p1_think, c_d, cluster_col="thread_cluster"), "or"),
            "thk_ipw": fmt_est(fit_cluster_robust_logit(df_p1_think, c_d, cluster_col="thread_cluster", weight_col="ht_ipw"), "or"),
        }

    # Lexical marker check on Pure Qwen3.8 S0/S1 Master's narratives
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

    re_zs = re.compile(r"专硕|专业型硕士|专业学位|四证合一|并轨|规培研究生|临硕|口硕|中医专硕")
    re_th = re.compile(r"毕业论文|大论文|小论文|盲审|开题|答辩|发文章|SCI|导师|课题组|做实验")
    zs_s01_ids = [sid for sid in df_q[df_q["Q2"] == "ZHUANSHUO"]["study_id"] if sid in s01_text]
    n_lex_zs = sum(1 for sid in zs_s01_ids if re_zs.search(s01_text[sid]))
    n_th_only = sum(1 for sid in zs_s01_ids if (not re_zs.search(s01_text[sid])) and re_th.search(s01_text[sid]))
    df_lex_strict = df_q[(df_q["Q2"] != "ZHUANSHUO") | (df_q["study_id"].isin({sid for sid in zs_s01_ids if re_zs.search(s01_text[sid])}))].copy()
    lexical_audit = {
        "n_zs_s01": len(zs_s01_ids),
        "n_zs_s2_withheld": int((df_q["Q2"] == "ZHUANSHUO").sum()) - len(zs_s01_ids),
        "n_explicit_marker": n_lex_zs,
        "pct_explicit_marker": round(100.0 * n_lex_zs / len(zs_s01_ids), 1),
        "n_thesis_only": n_th_only,
        "pct_thesis_only": round(100.0 * n_th_only / len(zs_s01_ids), 1),
        "strict_T02_aPR": fmt_est(fit_cluster_modified_poisson_apr(df_lex_strict, "T02"), "pr"),
        "strict_T02_aOR": fmt_est(fit_cluster_robust_logit(df_lex_strict, "T02", cluster_col="thread_cluster"), "or"),
        "strict_T11_aPR": fmt_est(fit_cluster_modified_poisson_apr(df_lex_strict, "T11"), "pr"),
        "strict_T11_aOR": fmt_est(fit_cluster_robust_logit(df_lex_strict, "T11", cluster_col="thread_cluster"), "or"),
    }

    # Stage table for Figure 3b (All stage-explicit included narratives + Explicit-resident in-training check)
    stage_rows = []
    for st_c in ("PRE", "EARLY_R1", "MID_R2", "LATE_R3_POST"):
        sub_st = [r for r in inc_q_rows if r.get("Q3") == st_c]
        n_st = len(sub_st)
        for th_c in THEMES_18:
            km = sum(1 for r in sub_st if th_c in (r.get("themes") or []))
            pv, lov, hiv = wilson_ci(km, n_st)
            stage_rows.append(
                {
                    "stage": st_c,
                    "n_stage": n_st,
                    "theme": th_c,
                    "k_mentions": km,
                    "pct": round(100.0 * pv, 3),
                    "wilson95_lo_pct": round(100.0 * lov, 3),
                    "wilson95_hi_pct": round(100.0 * hiv, 3),
                }
            )
    pd.DataFrame(stage_rows).to_csv(OUT_HRH / "fig3b_hrh_stage_salience.csv", index=False, encoding="utf-8-sig")

    in_train_exp = {}
    for st_c in ("EARLY_R1", "MID_R2", "LATE_R3_POST"):
        sub_e = df_q[df_q["Q3_raw"] == st_c]
        in_train_exp[st_c] = {
            "n": int(len(sub_e)),
            "themes_pct": {t: round(100.0 * float(sub_e[t].mean()), 1) for t in ("T02", "T04", "T06", "T09", "T11")},
        }

    # 6. Mean-Centered 4,096-d Coherence + 10,000 Parent-Thread Block Permutations on Exact 43,838 Included Units
    emb_dir = CKPT_DIR / "E1_embeddings_66727"
    shard_files = sorted(emb_dir.glob("emb_shard_*.npy"))
    all_emb_ids, arrs = [], []
    for sf in shard_files:
        all_emb_ids.extend(json.loads(sf.with_name(sf.stem + "_ids.json").read_text(encoding="utf-8")))
        arrs.append(np.load(sf))
    X_full = np.vstack(arrs).astype(np.float32)
    inc_idx, inc_sids = [], []
    for i, sid in enumerate(all_emb_ids):
        if qwen_map.get(sid, {}).get("Q1") == "INC" and sid in meta_map:
            inc_idx.append(i)
            inc_sids.append(sid)
    X_inc = X_full[inc_idx]
    del X_full, arrs
    X_centered = X_inc - X_inc.mean(axis=0, keepdims=True)
    X_c = (X_centered / np.maximum(np.linalg.norm(X_centered, axis=1, keepdims=True), 1e-8)).astype(np.float32)
    del X_inc, X_centered

    th_grps: Dict[str, List[int]] = defaultdict(list)
    for pos, sid in enumerate(inc_sids):
        th_grps[meta_map[sid]["thread_cluster"]].append(pos)
    th_keys = sorted(th_grps.keys())
    ord_pos = [p for tk in th_keys for p in th_grps[tk]]
    X_ord = X_c[ord_pos]
    sids_ord = [inc_sids[p] for p in ord_pos]
    N_inc = len(sids_ord)
    Y_ord = np.zeros((N_inc, 18), dtype=np.float32)
    for ri, sid in enumerate(sids_ord):
        ts = set(qwen_map[sid].get("themes") or [])
        for ki, th in enumerate(THEMES_18):
            if th in ts:
                Y_ord[ri, ki] = 1.0
    blk_slices = []
    cur = 0
    for tk in th_keys:
        lb = len(th_grps[tk])
        blk_slices.append(np.arange(cur, cur + lb, dtype=np.int32))
        cur += lb

    n_k = Y_ord.sum(axis=0)
    X_tot = X_ord.sum(axis=0)
    S_obs = Y_ord.T @ X_ord
    sn_obs = np.linalg.norm(S_obs, axis=-1)
    c_obs = S_obs / np.maximum(sn_obs[:, None], 1e-8)
    intra_mic = float(np.sum(sn_obs) / np.sum(n_k))
    inter_mic = float(np.sum((((c_obs @ X_tot) - sn_obs) / (N_inc - n_k)) * n_k) / np.sum(n_k))
    diff_mic = intra_mic - inter_mic

    km = MiniBatchKMeans(n_clusters=18, random_state=20261204, batch_size=4096, n_init=10)
    km.fit(X_ord)
    C_km = km.cluster_centers_.astype(np.float32)
    C_km /= np.maximum(np.linalg.norm(C_km, axis=1, keepdims=True), 1e-8)
    cos_18 = C_km @ c_obs.T
    ri_h, ci_h = linear_sum_assignment(-cos_18)
    diag_h = cos_18[ri_h, ci_h]
    hung_mean = float(np.mean(diag_h))
    n_ge050 = int(np.sum(diag_h >= 0.50))

    B_PERM = 10000
    BATCH = 50
    rng_p = np.random.default_rng(20261207)
    null_mic, null_hung = [], []
    for b0 in range(0, B_PERM, BATCH):
        bc = min(BATCH, B_PERM - b0)
        Yb = np.empty((bc * 18, N_inc), dtype=np.float32)
        for bi in range(bc):
            pb = rng_p.permutation(len(blk_slices))
            ip = np.concatenate([blk_slices[g] for g in pb])
            sh = int(rng_p.integers(0, N_inc))
            if sh:
                ip = np.roll(ip, sh)
            Yb[bi * 18 : (bi + 1) * 18, :] = Y_ord[ip].T
        Sb = (Yb @ X_ord).reshape(bc, 18, 4096)
        snb = np.linalg.norm(Sb, axis=-1)
        cub = Sb / np.maximum(snb[..., None], 1e-8)
        dtb = cub @ X_tot
        iu = np.sum(snb, axis=1) / float(np.sum(n_k))
        ou = np.sum(((dtb - snb) / (N_inc - n_k)[None, :]) * n_k[None, :], axis=1) / float(np.sum(n_k))
        null_mic.extend((iu - ou).tolist())
        for bi in range(bc):
            cmn = C_km @ cub[bi].T
            r0, c0 = linear_sum_assignment(-cmn)
            null_hung.append(float(np.mean(cmn[r0, c0])))

    nm_a = np.array(null_mic)
    nh_a = np.array(null_hung)
    manifold_1c = {
        "n_included": N_inc,
        "n_thread_blocks": len(blk_slices),
        "intra_cosine": round(intra_mic, 3),
        "inter_cosine": round(inter_mic, 3),
        "coherence_diff": round(diff_mic, 3),
        "null_median_95ci": [round(float(np.percentile(nm_a, 50)), 3), round(float(np.percentile(nm_a, 2.5)), 3), round(float(np.percentile(nm_a, 97.5)), 3)],
        "p_exceed_count": int(np.sum(nm_a >= diff_mic)),
        "hungarian_mean_cosine": round(hung_mean, 3),
        "hungarian_ge_050": n_ge050,
        "hungarian_null_median_95ci": [round(float(np.percentile(nh_a, 50)), 3), round(float(np.percentile(nh_a, 2.5)), 3), round(float(np.percentile(nh_a, 97.5)), 3)],
    }

    master_payload = {
        "corpus_1c_counts": {
            "n_total": 66727,
            "n_inc": len(inc_q_rows),
            "pct_inc": round(100.0 * len(inc_q_rows) / 66727.0, 1),
            "platform_inc": dict(Counter(r["platform"] for r in inc_q_rows)),
            "q1_breakdown": dict(Counter(qwen_map[k]["Q1"] for k in ids_all)),
            "q2_inc_breakdown": dict(Counter(r.get("Q2", "") for r in inc_q_rows)),
            "q3_inc_breakdown": dict(Counter(r.get("Q3", "") for r in inc_q_rows)),
            "n_stage_explicit": sum(1 for r in inc_q_rows if r.get("Q3") in ("PRE", "EARLY_R1", "MID_R2", "LATE_R3_POST")),
            "n_explicit_residents": int(len(df_q)),
            "n_unique_threads_residents": int(df_q["thread_cluster"].nunique()),
            "n_unique_authors_residents": int(df_q["anon_author_id"].nunique()),
            "n_non_bilibili_residents": int(len(df_non_bili)),
            "n_rich_longform_residents": int(len(df_rich)),
            "n_nonsat_le3_residents": int(len(df_nonsat)),
            "n_backfill_total": int(len(df_bf)),
            "n_backfill_added": n_bf_added,
            "n_unambig_usr": len(unambig_usr),
            "n_conflict_usr_excluded": n_conflict_usr,
            "n_pure_gemma4_residents": int(len(df_g)),
            "n_split_gemmaQ2_qwenY": int(len(df_split)),
            "n_dual_concordant_residents": int(len(df_conc)),
            "n_noviral_residents": int(len(df_noviral)),
            "n_r1_r3_residents": int(len(df_r13)),
            "T01_all_inc_pct": round(100.0 * sum(1 for r in inc_q_rows if "T01" in (r.get("themes") or [])) / len(inc_q_rows), 1),
            "T01_explicit_residents_pct": round(100.0 * float(df_q["T01"].mean()), 1),
        },
        "full_66727_iaa": full_iaa_summary,
        "modality_post_stratification_and_rg": post_strat_3,
        "paired_bootstrap_3checkpoints": paired_3_summary,
        "crisis_s2_3checkpoints": crisis_3_summary,
        "same_year_backfill": same_yr_summary,
        "two_phase_29915_decomposition": decomp_29k,
        "lexical_marker_audit": lexical_audit,
        "in_training_explicit_stages": in_train_exp,
        "manifold_1c_43838": manifold_1c,
    }
    out_p = OUT_HRH / "hrh_1c_master_metrics.json"
    out_p.write_text(json.dumps(master_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Saved {out_p}")
    print("  1C Counts:", master_payload["corpus_1c_counts"])
    print("  Manifold 1C:", manifold_1c)
    for r in table2_main_rows:
        print(f"  [{r['code']:14s}] ZS={r['zs_pct']} SP={r['shepei_pct']} WP={r['weipei_pct']} PhD={r['phd_pct']} | aPR={r['cluster_aPR']} (q={r['apr_fdr_q']}) | aOR={r['cluster_aOR']}")


if __name__ == "__main__":
    main()
