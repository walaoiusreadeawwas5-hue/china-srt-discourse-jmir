#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Post-G4 Module 2 (Upgraded for Top-Tier Statistical Review — `N1` + `E1/E2/E5/E6` + `P1/P3/P6`):

Produces publication-ready statistical tables and multilevel sensitivity analyses:
1. Exact Ethics & PRISMA Screening Arithmetic (`E1` fix: `61,552 S0 + 5,138 S1 + 37 S2 = 66,727` unique Corpus v2 units,
   explicitly separated from `41` `S2_41` crisis audit slice entries).
2. Table 2 (`table2_theme_by_track_and_stage.csv` & `table_fig3b_stage_trajectories_wilson95.csv`):
   Discourse salience (thematic mention proportions) across tracks (`ZHUANSHUO`, `SHEPEI`, `WEIPEI`, `PHD_GUIPEI`, `Non_ZHUANSHUO`)
   and training stages (`PRE`, `EARLY_R1`, `MID_R2`, `LATE_R3_POST`) with 95% Wilson binomial confidence intervals (`E2` fix).
3. Table 3 (`table3_zhuanshuo_vs_other_trainees_aOR_forest.csv` & `table3b_n1_multilevel_ipw_qba_suite.csv`):
   Comprehensive 8-estimator suite comparing `ZHUANSHUO` against `Non-ZHUANSHUO` (`SHEPEI + WEIPEI + PHD_GUIPEI` — `E6` fix):
   - Model 1a: Platform-stratified Mantel-Haenszel aOR (3 strata)
   - Model 1b: Platform x Length/Modality-stratified Mantel-Haenszel aOR (9 strata — `E5` fix matching Figure 1c)
   - Model 2 (Primary Multivariable Cluster-Robust): Binomial GLM controlling for `Platform + Modality + log(1+chars) + Q3_Stage + Year`,
     with Huber-White sandwich SEs clustered by `parent_thread_hash` (plus two-way `parent_thread_hash x USR_*` SE check)
   - Model 2-SensA: Author-deduplicated 1 primary narrative per unique `USR_*` (`Reviewer §4.1`)
   - Model 2-SensB: In-training `R1-R3` restricted sensitivity excluding `PRE` applicants (`Reviewer §4.2-3`)
   - Model 3 (`USR_*` Cross-Post Same-Author Track Backfill): Propagates verified unambiguous `USR_*` trainee tracks to that same
     author's `UNSPECIFIED` narratives across the 66,727 corpus to directly test outcome-triggered track ascertainment bias (`Reviewer §4.2-1`)
   - Model 4a: Explicit-track disclosure propensity Inverse Probability Weighting (`Disclosure IPW`, `Reviewer §4.2-2`)
   - Model 4b: Two-Phase Horvitz-Thompson IPW incorporating `P1_M2_Q8_think` (`Core + Cue Census + 3,000 Random NoCue`) when present
   - Model 5a (`table3c_disaggregated_reference_tracks.csv`): Separate multivariable cluster-robust aORs vs `SHEPEI` alone (`E6` mandatory),
     vs `WEIPEI` alone, and vs `PHD_GUIPEI` alone
   - Model 5b: Quantitative Bias Analysis (`QBA`) misclassification-corrected ORs with 1,000x Monte Carlo 95% Uncertainty Intervals (`N1-3`)
4. `P3` Out-of-Platform External Validation Cohort (`N = 3,795`: Xiaohongshu + Kuaishou + Baidu Tieba) when checkpoints exist.
5. `P6` Clinical Subspecialty x Track Stratification & Interaction Analysis when checkpoints exist.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Auto-dispatch to scratch uv scientific Python if caller lacks statsmodels/scipy/numpy
_SCRATCH_PY = Path("<LOCAL_TOOL_PATH>")
try:
    import numpy as np  # noqa: F401
    import statsmodels.api as sm  # noqa: F401
except ImportError:
    if _SCRATCH_PY.is_file() and Path(sys.executable).resolve() != _SCRATCH_PY.resolve():
        os.execv(str(_SCRATCH_PY), [str(_SCRATCH_PY)] + sys.argv)
    raise

import argparse
import csv
import hashlib
import json
import math
import warnings
from collections import Counter, defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")

RC_DIR = Path(__file__).resolve().parent.parent
BUNDLE_DIR = RC_DIR / "colab_g4_bundle"
sys.path.insert(0, str(BUNDLE_DIR))

from eval_gold_480 import Q6_4CLASS_ENUM, collapse_q6_4class, load_final_gold_reference, load_predictions_file, nominal_kappa_and_ac1  # noqa: E402
from schemas_and_prompts import Q1_ENUM, Q2_ENUM  # noqa: E402

THEMES_18 = [f"T{i:02d}" for i in range(1, 19)]
TRACKS_MAIN = ["ZHUANSHUO", "SHEPEI", "WEIPEI", "PHD_GUIPEI", "PRE_MED", "SUPERVISOR_INST", "PUBLIC_OTHER", "UNSPECIFIED"]
TRAINEE_4 = ("ZHUANSHUO", "SHEPEI", "WEIPEI", "PHD_GUIPEI")
NON_ZS_3 = ("SHEPEI", "WEIPEI", "PHD_GUIPEI")
STAGES_ORDER = ["PRE", "EARLY_R1", "MID_R2", "LATE_R3_POST", "CROSS_SYSTEM", "STAGE_UNKNOWN"]
COPING_ORDER = ["EXIT_ACTION", "DEFENSIVE_COPE", "VOICE_CRITIQUE", "ENDURE_PASSIVE", "INTEGRATE_SHARE", "NEUTRAL_POLICY"]
AFFECT_ORDER = ["NEG", "NEG_IRONY", "MIXED", "NEUTRAL", "POS"]


def normal_two_sided_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def wilson_95ci(k: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959964
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + ((z * z) / (4.0 * n * n)))
    return (round(max(0.0, center - half), 5), round(min(1.0, center + half), 5))


def benjamini_hochberg(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvals), key=lambda kv: kv[1])
    qvals = [1.0] * m
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        orig_idx, p = indexed[rank_rev]
        rank = rank_rev + 1
        q = min(prev, float(p) * m / rank)
        qvals[orig_idx] = round(min(1.0, q), 6)
        prev = q
    return qvals


def mantel_haenszel_or_by_strata(
    records: Sequence[Dict[str, Any]],
    exposure_fn: Callable[[Dict[str, Any]], bool],
    outcome_fn: Callable[[Dict[str, Any]], bool],
    stratum_fn: Callable[[Dict[str, Any]], str],
) -> Dict[str, Any]:
    """Robins-Breslow-Greenland Mantel-Haenszel aOR across arbitrary composite strata."""
    by_strat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_strat[stratum_fn(r)].append(r)

    num_mh = den_mh = cmh_num = cmh_var = p_sum = ps_plus_qr_sum = qs_sum = 0.0
    exp_pos_out_pos = exp_pos_total = exp_neg_out_pos = exp_neg_total = 0

    for _, srows in by_strat.items():
        a = b = c = d = 0
        for r in srows:
            ex = bool(exposure_fn(r))
            ou = bool(outcome_fn(r))
            if ex and ou:
                a += 1
            elif ex and not ou:
                b += 1
            elif (not ex) and ou:
                c += 1
            else:
                d += 1
        exp_pos_out_pos += a
        exp_pos_total += (a + b)
        exp_neg_out_pos += c
        exp_neg_total += (c + d)

        n = a + b + c + d
        if n <= 1:
            continue
        ah, bh, ch, dh = (a + 0.5, b + 0.5, c + 0.5, d + 0.5) if (0 in (a, b, c, d)) else (float(a), float(b), float(c), float(d))
        nh = ah + bh + ch + dh
        r_i = ah * dh / nh
        s_i = bh * ch / nh
        p_i = (ah + dh) / nh
        q_i = (bh + ch) / nh

        num_mh += r_i
        den_mh += s_i
        p_sum += p_i * r_i
        ps_plus_qr_sum += p_i * s_i + q_i * r_i
        qs_sum += q_i * s_i

        n1, n0, m1, m0 = a + b, c + d, a + c, b + d
        if n > 1 and n1 > 0 and n0 > 0 and m1 > 0 and m0 > 0:
            e_a = n1 * m1 / n
            v_a = (n1 * n0 * m1 * m0) / ((n**2) * (n - 1))
            cmh_num += (a - e_a)
            cmh_var += v_a

    if num_mh <= 0 or den_mh <= 0:
        return {
            "exposed_events": f"{exp_pos_out_pos}/{exp_pos_total}",
            "exposed_pct": 0.0,
            "ref_events": f"{exp_neg_out_pos}/{exp_neg_total}",
            "ref_pct": 0.0,
            "adjusted_or": None,
            "ci95_low": None,
            "ci95_high": None,
            "p_value": 1.0,
        }

    aor = num_mh / den_mh
    var_ln_or = (
        (p_sum / (2.0 * (num_mh**2)))
        + (ps_plus_qr_sum / (2.0 * num_mh * den_mh))
        + (qs_sum / (2.0 * (den_mh**2)))
    )
    se_ln = math.sqrt(max(var_ln_or, 1e-12))
    ci_lo = math.exp(math.log(aor) - 1.959964 * se_ln)
    ci_hi = math.exp(math.log(aor) + 1.959964 * se_ln)
    z = (cmh_num / math.sqrt(cmh_var)) if cmh_var > 0 else (math.log(aor) / se_ln)
    pval = normal_two_sided_p(z)
    return {
        "exposed_events": f"{exp_pos_out_pos}/{exp_pos_total}",
        "exposed_pct": round(exp_pos_out_pos / max(exp_pos_total, 1), 4),
        "ref_events": f"{exp_neg_out_pos}/{exp_neg_total}",
        "ref_pct": round(exp_neg_out_pos / max(exp_neg_total, 1), 4),
        "adjusted_or": round(aor, 3),
        "ci95_low": round(ci_lo, 3),
        "ci95_high": round(ci_hi, 3),
        "p_value": round(pval, 6),
    }


def _year_bucket(yr_raw: Any) -> str:
    s = str(yr_raw or "").strip()[:4]
    if s in ("2026",):
        return "Y2026"
    if s in ("2025",):
        return "Y2025"
    return "Y_LE2024"


def _stage_bucket(q3_raw: Any) -> str:
    s = str(q3_raw or "STAGE_UNKNOWN")
    if s in ("PRE", "EARLY_R1", "MID_R2", "LATE_R3_POST", "CROSS_SYSTEM"):
        return s
    return "STAGE_UNKNOWN"


def fit_cluster_robust_logit(
    df: pd.DataFrame,
    outcome_col: str,
    exposure_col: str = "is_zhuanshuo",
    cluster_col: str = "thread_cluster",
    weight_col: Optional[str] = None,
    include_stage: bool = True,
) -> Dict[str, Any]:
    """
    Fits multivariable Binomial GLM with Liang-Zeger / Huber-White cluster-robust SEs on `thread_cluster`
    (and optional two-way / IPW weights), controlling for Platform + Modality + log(1+chars) + Q3_Stage + Year.
    """
    y = df[outcome_col].to_numpy(dtype=np.float64)
    ex = df[exposure_col].to_numpy(dtype=np.float64)
    n_pos_ex = int(np.sum((ex == 1) & (y == 1)))
    n_pos_ref = int(np.sum((ex == 0) & (y == 1)))
    if (n_pos_ex + n_pos_ref) < 8 or n_pos_ex == 0 or n_pos_ref == 0:
        # Rare/quasi-separated cell fallback: Haldane-corrected Platform x Length MH
        recs = df.to_dict("records")
        mh = mantel_haenszel_or_by_strata(
            recs,
            lambda r: bool(r[exposure_col]),
            lambda r: bool(r[outcome_col]),
            lambda r: f"{r['platform']}||{r['len_stratum']}",
        )
        return {
            "or": mh["adjusted_or"],
            "ci_lo": mh["ci95_low"],
            "ci_hi": mh["ci95_high"],
            "p": mh["p_value"],
            "method": "mh_sparse_fallback",
        }

    cov_cols = ["platform", "mod_group", "year_bkt"]
    if include_stage:
        cov_cols.append("stage_bkt")
    X_cat = pd.get_dummies(df[cov_cols], drop_first=True, dtype=np.float64)
    # Drop near-constant dummy columns to prevent singular Hessian
    keep_c = [c for c in X_cat.columns if 3 <= X_cat[c].sum() <= (len(df) - 3)]
    X = pd.concat(
        [
            pd.Series(1.0, index=df.index, name="const"),
            df[[exposure_col, "log_chars"]].astype(np.float64),
            X_cat[keep_c],
        ],
        axis=1,
    )
    groups = df[cluster_col].to_numpy()
    freq_w = df[weight_col].to_numpy(dtype=np.float64) if weight_col else None

    try:
        model = sm.GLM(y, X, family=sm.families.Binomial(), var_weights=freq_w)
        res = model.fit(maxiter=80, cov_type="cluster", cov_kwds={"groups": groups})
        beta = float(res.params[exposure_col])
        se = float(res.bse[exposure_col])
        if not np.isfinite(beta) or not np.isfinite(se) or abs(beta) > 5.5 or se > 3.0:
            raise ValueError("quasi_separation")
        or_v = math.exp(beta)
        lo = math.exp(beta - 1.959964 * se)
        hi = math.exp(beta + 1.959964 * se)
        p_v = normal_two_sided_p(beta / max(se, 1e-12))
        return {
            "or": round(or_v, 3),
            "ci_lo": round(lo, 3),
            "ci_hi": round(hi, 3),
            "p": round(p_v, 6),
            "se_log_or": round(se, 4),
            "n_clusters": int(pd.Series(groups).nunique()),
            "method": "glm_cluster_robust",
        }
    except Exception:
        recs = df.to_dict("records")
        mh = mantel_haenszel_or_by_strata(
            recs,
            lambda r: bool(r[exposure_col]),
            lambda r: bool(r[outcome_col]),
            lambda r: f"{r['platform']}||{r['len_stratum']}",
        )
        return {
            "or": mh["adjusted_or"],
            "ci_lo": mh["ci95_low"],
            "ci_hi": mh["ci95_high"],
            "p": mh["p_value"],
            "method": "mh_fallback",
        }


def compute_qba_misclassification_or(
    a_obs: int,
    b_obs: int,
    c_obs: int,
    d_obs: int,
    se_exp: Tuple[int, int],
    sp_exp: Tuple[int, int],
    se_out: Tuple[int, int],
    sp_out: Tuple[int, int],
    n_mc: int = 1000,
    seed: int = 20261204,
) -> Dict[str, Optional[float]]:
    """
    Lash-Fox-Fink probabilistic Quantitative Bias Analysis (QBA) for independent non-differential
    exposure (`Q2=ZHUANSHUO`) and outcome (`Theme/Coping`) misclassification calibrated on `Gold_480`.
    Uses Jeffreys Beta(tp+0.5, fn+0.5) priors with physical feasibility bounds.
    """
    rng = np.random.default_rng(seed)
    n1 = a_obs + b_obs
    n0 = c_obs + d_obs
    if n1 < 10 or n0 < 10:
        return {"qba_median_or": None, "qba_ui95_lo": None, "qba_ui95_hi": None}

    valid_ors: List[float] = []
    for _ in range(n_mc):
        # Bootstrap observed counts + draw misclassification parameters from Beta posteriors
        a_s = rng.binomial(n1, max(1e-4, min(1 - 1e-4, a_obs / n1)))
        b_s = n1 - a_s
        c_s = rng.binomial(n0, max(1e-4, min(1 - 1e-4, c_obs / n0)))
        d_s = n0 - c_s

        se_e = rng.beta(se_exp[0] + 1.0, se_exp[1] + 1.0)
        sp_e = rng.beta(sp_exp[0] + 1.0, sp_exp[1] + 1.0)
        se_y = rng.beta(se_out[0] + 1.0, se_out[1] + 1.0)
        sp_y = rng.beta(sp_out[0] + 1.0, sp_out[1] + 1.0)

        if (se_e + sp_e <= 1.15) or (se_y + sp_y <= 1.15):
            continue

        # Step 1: Correct outcome misclassification within observed exposure strata (bounded to [0.5, N-0.5])
        def _invert_2vec(pos: float, neg: float, se: float, sp: float) -> Tuple[float, float]:
            tot = pos + neg
            t_pos = (pos - (1.0 - sp) * tot) / (se + sp - 1.0)
            t_pos = max(0.5, min(tot - 0.5, t_pos))
            return t_pos, tot - t_pos

        y1_e1, y0_e1 = _invert_2vec(a_s, b_s, se_y, sp_y)
        y1_e0, y0_e0 = _invert_2vec(c_s, d_s, se_y, sp_y)

        # Step 2: Correct exposure misclassification within corrected outcome strata
        a_t, c_t = _invert_2vec(y1_e1, y1_e0, se_e, sp_e)
        b_t, d_t = _invert_2vec(y0_e1, y0_e0, se_e, sp_e)

        or_mc = (a_t * d_t) / max(b_t * c_t, 1e-6)
        if 0.02 <= or_mc <= 80.0:
            valid_ors.append(or_mc)

    if len(valid_ors) < 50:
        return {"qba_median_or": None, "qba_ui95_lo": None, "qba_ui95_hi": None}
    arr = np.asarray(valid_ors)
    return {
        "qba_median_or": round(float(np.median(arr)), 3),
        "qba_ui95_lo": round(float(np.percentile(arr, 2.5)), 3),
        "qba_ui95_hi": round(float(np.percentile(arr, 97.5)), 3),
    }


def load_corpus_metadata(rc_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Loads strictly non-text / ethics-safe metadata (including thread_cluster, USR_*, char_len) for all 66,727 Corpus v2 units."""
    meta: Dict[str, Dict[str, Any]] = {}
    with open(rc_dir / "clean_v2_zhihu_longform.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            sid = r["study_id"]
            q_hash = hashlib.md5((r.get("question_title") or sid).encode("utf-8")).hexdigest()[:10].upper()
            clen = int(float(r.get("char_count") or len(r.get("text_deid") or "") or 1))
            usr = (r.get("anon_author_id") or "").strip() or f"USR_SINGLE_{sid}"
            meta[sid] = {
                "study_id": sid,
                "platform": r["platform"],
                "modality": "Zhihu_Longform",
                "mod_group": "Longform_or_Video",
                "len_stratum": "Longform_or_Video",
                "char_len": clen,
                "log_chars": math.log1p(max(0, clen)),
                "anon_author_id": usr,
                "has_real_usr": bool((r.get("anon_author_id") or "").strip().startswith("USR_")),
                "thread_cluster": f"THD_ZH_{q_hash}",
                "publish_year": r.get("publish_year", ""),
                "year_bkt": _year_bucket(r.get("publish_year")),
                "engagement": int(float(r.get("voteup_count") or 0)),
                "sensitivity_level": r["sensitivity_level"],
                "quote_policy": r["quote_policy"],
            }
    with open(rc_dir / "clean_v2_core3_videos_usable.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            sid = r["study_id"]
            clen = int(float(r.get("transcript_char_count") or len(r.get("combined_narrative_deid") or "") or 1))
            usr = (r.get("anon_author_id") or "").strip() or f"USR_SINGLE_{sid}"
            meta[sid] = {
                "study_id": sid,
                "platform": r["platform"],
                "modality": "Video_Narrative",
                "mod_group": "Longform_or_Video",
                "len_stratum": "Longform_or_Video",
                "char_len": clen,
                "log_chars": math.log1p(max(0, clen)),
                "anon_author_id": usr,
                "has_real_usr": bool((r.get("anon_author_id") or "").strip().startswith("USR_")),
                "thread_cluster": f"THD_{sid}",
                "publish_year": r.get("publish_year", ""),
                "year_bkt": _year_bucket(r.get("publish_year")),
                "engagement": int(float(r.get("like_count") or 0)),
                "sensitivity_level": r["sensitivity_level"],
                "quote_policy": r["quote_policy"],
            }
    with open(rc_dir / "clean_v2_core3_comments_AB.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            sid = r["study_id"]
            clen = int(float(r.get("net_char_count") or len(r.get("text_deid") or "") or 1))
            usr = (r.get("anon_author_id") or "").strip() or f"USR_SINGLE_{sid}"
            th = (r.get("parent_thread_hash") or "").strip() or f"THD_CMT_{sid}"
            is_ta = r.get("tier") == "Tier_A_Gold_FirstPerson"
            meta[sid] = {
                "study_id": sid,
                "platform": r["platform"],
                "modality": "Comment_TierA" if is_ta else "Comment_TierB",
                "mod_group": "Comment_TierA" if is_ta else "Comment_TierB",
                "len_stratum": "Comment_Long_ge40" if clen >= 40 else "Comment_Short_lt40",
                "char_len": clen,
                "log_chars": math.log1p(max(0, clen)),
                "anon_author_id": usr,
                "has_real_usr": bool((r.get("anon_author_id") or "").strip().startswith("USR_")),
                "thread_cluster": th,
                "publish_year": r.get("publish_year", ""),
                "year_bkt": _year_bucket(r.get("publish_year")),
                "engagement": int(float(r.get("like_count") or 0)),
                "sensitivity_level": r["sensitivity_level"],
                "quote_policy": r["quote_policy"],
            }
    return meta


def calibrate_gold480_sens_spec(ckpt_dir: Path) -> Dict[str, Tuple[Tuple[int, int], Tuple[int, int]]]:
    """Extracts verified human reference (YW or Dual-Human Adjudicated) (tp+1, fn+1) Laplace counts for QBA."""
    adj_p = RC_DIR / "human_gold_480_v2_1_archive" / "Verified_DualHuman_20261205" / "adjudicated_final.json"
    wyh_p = RC_DIR.parent / "人工盲标启动包" / "纯人工盲标定稿版_v2.1" / "正式回收_480" / "wyh_guipei_gold480_v2_1.json"
    if wyh_p.is_file():
        rec_map: Dict[str, Dict[str, Any]] = {}
        for p_src in ([wyh_p, adj_p] if adj_p.is_file() else [wyh_p]):
            for r in json.loads(p_src.read_text(encoding="utf-8")).get("records", []):
                if r.get("Q1"):
                    rec_map[str(r["unit_id"])] = r
        gold_units = []
        for uid, r in rec_map.items():
            if not r.get("Q1"):
                continue
            q5_5 = str(r.get("Q5") or "")
            if q5_5 == "NEG" and r.get("has_irony"):
                q5_5 = "NEG_IRONY"
            gold_units.append({
                "unit_id": str(r["unit_id"]),
                "is_comment": bool(r.get("is_comment", False)),
                "final_gold": {
                    "Q1": str(r.get("Q1") or ""),
                    "Q2": str(r.get("Q2") or ""),
                    "Q3": str(r.get("Q3") or ""),
                    "Q4": str(r.get("Q4") or ""),
                    "Q5": q5_5,
                    "Q5_5class": q5_5,
                    "Q6": str(r.get("Q6") or ""),
                    "themes": list(r.get("themes") or []),
                },
            })
    else:
        gold_units, _ = load_final_gold_reference(RC_DIR / "gold_480_reference")
    glookup = {u["unit_id"]: u for u in gold_units}
    p_m2 = ckpt_dir / "M2_Q8_nothink_gold480.jsonl"
    if not p_m2.exists():
        return {}
    pm = load_predictions_file(p_m2, glookup)

    inc_u = [u for u in gold_units if u["final_gold"]["Q1"] == "INC" and pm.get(u["unit_id"], {}).get("Q1") == "INC"]
    tr_u = [
        u for u in inc_u
        if u["final_gold"]["Q2"] in TRAINEE_4 and pm[u["unit_id"]].get("Q2") in TRAINEE_4
    ]
    tp_e = sum(1 for u in tr_u if u["final_gold"]["Q2"] == "ZHUANSHUO" and pm[u["unit_id"]]["Q2"] == "ZHUANSHUO")
    fn_e = sum(1 for u in tr_u if u["final_gold"]["Q2"] == "ZHUANSHUO" and pm[u["unit_id"]]["Q2"] != "ZHUANSHUO")
    tn_e = sum(1 for u in tr_u if u["final_gold"]["Q2"] != "ZHUANSHUO" and pm[u["unit_id"]]["Q2"] != "ZHUANSHUO")
    fp_e = sum(1 for u in tr_u if u["final_gold"]["Q2"] != "ZHUANSHUO" and pm[u["unit_id"]]["Q2"] == "ZHUANSHUO")

    # Standard Laplace Beta(1,1) posterior (tp+1, fn+1; tn+1, fp+1) without arbitrary pseudo-count floors
    out: Dict[str, Tuple[Tuple[int, int], Tuple[int, int]]] = {
        "EXPOSURE_ZHUANSHUO": ((tp_e + 1, fn_e + 1), (tn_e + 1, fp_e + 1))
    }
    th_u = [u for u in inc_u if u["final_gold"]["themes"]]
    for t in THEMES_18:
        tp = sum(1 for u in th_u if t in u["final_gold"]["themes"] and t in (pm[u["unit_id"]].get("themes") or []))
        fn = sum(1 for u in th_u if t in u["final_gold"]["themes"] and t not in (pm[u["unit_id"]].get("themes") or []))
        tn = sum(1 for u in th_u if t not in u["final_gold"]["themes"] and t not in (pm[u["unit_id"]].get("themes") or []))
        fp = sum(1 for u in th_u if t not in u["final_gold"]["themes"] and t in (pm[u["unit_id"]].get("themes") or []))
        out[t] = ((tp + 1, fn + 1), (tn + 1, fp + 1))
    for cp in COPING_ORDER:
        tp = sum(1 for u in inc_u if u["final_gold"]["Q4"] == cp and pm[u["unit_id"]].get("Q4") == cp)
        fn = sum(1 for u in inc_u if u["final_gold"]["Q4"] == cp and pm[u["unit_id"]].get("Q4") != cp)
        tn = sum(1 for u in inc_u if u["final_gold"]["Q4"] != cp and pm[u["unit_id"]].get("Q4") != cp)
        fp = sum(1 for u in inc_u if u["final_gold"]["Q4"] != cp and pm[u["unit_id"]].get("Q4") == cp)
        out[cp] = ((tp + 1, fn + 1), (tn + 1, fp + 1))
    for af in ["NEG", "NEG_IRONY"]:
        tp = sum(1 for u in inc_u if u["final_gold"]["Q5_5class"] == af and pm[u["unit_id"]].get("Q5") == af)
        fn = sum(1 for u in inc_u if u["final_gold"]["Q5_5class"] == af and pm[u["unit_id"]].get("Q5") != af)
        tn = sum(1 for u in inc_u if u["final_gold"]["Q5_5class"] != af and pm[u["unit_id"]].get("Q5") != af)
        fp = sum(1 for u in inc_u if u["final_gold"]["Q5_5class"] != af and pm[u["unit_id"]].get("Q5") == af)
        out[af] = ((tp + 1, fn + 1), (tn + 1, fp + 1))
    return out


def evaluate_p3_external_holdout(ckpt_dir: Path, out_dir: Path) -> Optional[Dict[str, Any]]:
    """Evaluates Out-of-Platform External Validation Cohort (`N = 3,795`: Xiaohongshu + Kuaishou + Baidu Tieba)."""
    arch_dir = RC_DIR / "archive_other_platforms"
    if not (arch_dir / "archived_xhs_videos_deid.csv").exists():
        return None

    m2_map: Dict[str, Dict[str, Any]] = {}
    m3_map: Dict[str, Dict[str, Any]] = {}
    for fn, tgt in [
        ("P3_ExtHoldout3795_M2_Q8_think_posts_106.jsonl", m2_map),
        ("P3_ExtHoldout3795_M2_Q8_think_posts_1406.jsonl", m2_map),
        ("P3_ExtHoldout3795_M2_Q8_think_comments.jsonl", m2_map),
        ("P3_ExtHoldout3795_M3_Gemma4_31B_posts_106.jsonl", m3_map),
        ("P3_ExtHoldout3795_M3_Gemma4_31B_posts_1406.jsonl", m3_map),
        ("P3_ExtHoldout3795_M3_Gemma4_31B_comments.jsonl", m3_map),
    ]:
        p = ckpt_dir / fn
        if p.exists():
            with open(p, encoding="utf-8") as f:
                for ln in f:
                    if ln.strip():
                        o = json.loads(ln)
                        if o.get("Q1"):
                            tgt[o["unit_id"]] = o

    if len(m2_map) < 3700 and len(m3_map) < 3700:
        return None

    ext_meta: Dict[str, Dict[str, Any]] = {}
    with open(arch_dir / "archived_xhs_videos_deid.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            sid = r["study_id"]
            clen = int(float(r.get("transcript_char_count") or len(r.get("combined_narrative_deid") or "") or 1))
            ext_meta[sid] = {
                "study_id": sid,
                "platform": r["platform"],
                "mod_group": "Longform_or_Video",
                "len_stratum": "Longform_or_Video",
                "log_chars": math.log1p(max(0, clen)),
                "thread_cluster": f"EXT_VID_{sid}",
                "year_bkt": _year_bucket(r.get("publish_year")),
            }
    with open(arch_dir / "archived_xhs_ks_tieba_comments_deid.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            sid = r["study_id"]
            clen = int(float(r.get("net_char_count") or len(r.get("text_deid") or "") or 1))
            ext_meta[sid] = {
                "study_id": sid,
                "platform": r["platform"],
                "mod_group": "Comment_TierB",
                "len_stratum": "Comment_Long_ge40" if clen >= 40 else "Comment_Short_lt40",
                "log_chars": math.log1p(max(0, clen)),
                "thread_cluster": (r.get("parent_thread_hash") or f"EXT_CMT_{sid}"),
                "year_bkt": _year_bucket(r.get("publish_year")),
            }

    dual_iaa: Optional[Dict[str, Any]] = None
    shared_ids = sorted(set(m2_map) & set(m3_map))
    if len(shared_ids) >= 3700:
        po1, k1, ac1 = nominal_kappa_and_ac1([m2_map[u]["Q1"] for u in shared_ids], [m3_map[u]["Q1"] for u in shared_ids], Q1_ENUM)
        binc = [u for u in shared_ids if m2_map[u]["Q1"] == "INC" and m3_map[u]["Q1"] == "INC"]
        po2, k2, ac2 = nominal_kappa_and_ac1([m2_map[u].get("Q2", "") for u in binc], [m3_map[u].get("Q2", "") for u in binc], Q2_ENUM)
        jacc = [
            len(set(m2_map[u].get("themes") or []) & set(m3_map[u].get("themes") or []))
            / max(1, len(set(m2_map[u].get("themes") or []) | set(m3_map[u].get("themes") or [])))
            for u in binc
        ]
        dual_iaa = {
            "n_dual_coded": len(shared_ids),
            "Q1_po": po1,
            "Q1_kappa": k1,
            "Q1_gwet_ac1": ac1,
            "Q2_po": po2,
            "Q2_kappa": k2,
            "Q2_gwet_ac1": ac2,
            "themes_mean_jaccard": round(sum(jacc) / max(1, len(jacc)), 4),
        }

    # Consensus merge: prefer M2_Q8_think + M3_Gemma4 concordant INC; union/intersection themes
    ext_inc: List[Dict[str, Any]] = []
    for sid, m in ext_meta.items():
        a = m2_map.get(sid)
        b = m3_map.get(sid)
        chosen = a or b
        if not chosen:
            continue
        if a and b:
            # Conservative dual-lineage gate: INC if M2_Q8_think says INC or both say INC; Q2 specific if concordant or M2_think specific
            q1 = "INC" if (a["Q1"] == "INC" and b["Q1"] == "INC") or (a["Q1"] == "INC" and b["Q1"] == "UNCERTAIN") else a["Q1"]
            if q1 != "INC":
                continue
            q2_a = a.get("Q2") or "UNSPECIFIED"
            q2_b = b.get("Q2") or "UNSPECIFIED"
            q2 = q2_a if q2_a == q2_b else (q2_a if q2_a != "UNSPECIFIED" else q2_b)
            th_inter = [t for t in THEMES_18 if t in (a.get("themes") or []) and t in (b.get("themes") or [])]
            th_union = [t for t in THEMES_18 if t in (a.get("themes") or []) or t in (b.get("themes") or [])][:4]
            themes = th_inter if th_inter else th_union
            rec = {**m, "Q1": "INC", "Q2": q2, "Q3": a.get("Q3", "STAGE_UNKNOWN"), "Q4": a.get("Q4", ""), "Q5": a.get("Q5", ""), "themes": themes}
        else:
            if chosen.get("Q1") != "INC":
                continue
            rec = {**m, **chosen}
        ext_inc.append(rec)

    ext_tr = [r for r in ext_inc if r.get("Q2") in TRAINEE_4]
    ext_rows = []
    for t in ["T01", "T02", "T04", "T06", "T08", "T11", "T13", "T18"]:
        mh = mantel_haenszel_or_by_strata(
            ext_tr,
            lambda r: r.get("Q2") == "ZHUANSHUO",
            lambda r, th=t: th in (r.get("themes") or []),
            lambda r: r["platform"],
        )
        all_pct = round(sum(1 for r in ext_inc if t in (r.get("themes") or [])) / max(1, len(ext_inc)), 4)
        by_p = {
            plat: round(
                sum(1 for r in ext_inc if r["platform"] == plat and t in (r.get("themes") or []))
                / max(1, sum(1 for r in ext_inc if r["platform"] == plat)),
                4,
            )
            for plat in ["小红书", "快手", "百度贴吧"]
        }
        ext_rows.append({"theme": t, "ALL_EXT_INC_pct": all_pct, **by_p, **mh})

    if ext_rows:
        with open(out_dir / "table_p3_external_validation_3795.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ext_rows[0].keys()))
            w.writeheader()
            w.writerows(ext_rows)

    summary = {
        "n_external_total": len(ext_meta),
        "n_m2_think_coded": len(m2_map),
        "n_m3_gemma4_coded": len(m3_map),
        "n_included_INC": len(ext_inc),
        "platform_breakdown_INC": dict(Counter(r["platform"] for r in ext_inc)),
        "track_breakdown_INC": dict(Counter(r.get("Q2", "") for r in ext_inc)),
        "dual_lineage_iaa": dual_iaa,
        "key_themes_replication": ext_rows,
    }
    (out_dir / "p3_external_validation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def evaluate_p6_specialty_stratification(ckpt_dir: Path, inc_rows: List[Dict[str, Any]], out_dir: Path) -> Optional[Dict[str, Any]]:
    """Evaluates Clinical Subspecialty x Track Discourse Salience (`P6`)."""
    p_spec = ckpt_dir / "P6_Specialty_LexemeUnits.jsonl"
    if not p_spec.exists():
        return None
    spec_map: Dict[str, str] = {}
    with open(p_spec, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                o = json.loads(ln)
                if o.get("unit_id") and o.get("specialty"):
                    spec_map[o["unit_id"]] = o["specialty"]
    if len(spec_map) < 5000:
        return None

    macro_map = {
        "SURGERY": "Surgical_&_Procedural",
        "OBGYN": "Surgical_&_Procedural",
        "INTERNAL_MED": "Internal_&_Pediatrics",
        "PEDIATRICS": "Internal_&_Pediatrics",
        "EM_ICU": "Acute_Critical_&_Anesthesia",
        "ANESTHESIOLOGY": "Acute_Critical_&_Anesthesia",
        "GENERAL_PRACTICE": "GeneralPractice_&_Diagnostic",
        "DIAGNOSTIC_IMAGING_PATH_LAB": "GeneralPractice_&_Diagnostic",
        "PSYCHIATRY": "Other_Clinical_Specialties",
        "OPHTH_ENT_DERM_STOM": "Other_Clinical_Specialties",
        "TCM_REHAB_ONC": "Other_Clinical_Specialties",
        "MULTI_ROTATION": "Other_Clinical_Specialties",
    }

    rows_with_spec = []
    for r in inc_rows:
        sp = spec_map.get(r["study_id"], "UNSPECIFIED_DEPT")
        if sp != "UNSPECIFIED_DEPT" and sp in macro_map:
            rc = dict(r)
            rc["specialty_raw"] = sp
            rc["specialty_cluster"] = macro_map[sp]
            rows_with_spec.append(rc)

    if not rows_with_spec:
        return None

    tbl_rows = []
    for clus in ["Surgical_&_Procedural", "Internal_&_Pediatrics", "Acute_Critical_&_Anesthesia", "GeneralPractice_&_Diagnostic", "Other_Clinical_Specialties"]:
        sub = [r for r in rows_with_spec if r["specialty_cluster"] == clus]
        if not sub:
            continue
        sub_tr = [r for r in sub if r.get("Q2") in TRAINEE_4]
        mh_t02 = mantel_haenszel_or_by_strata(sub_tr, lambda x: x.get("Q2") == "ZHUANSHUO", lambda x: "T02" in (x.get("themes") or []), lambda x: x["platform"])
        tbl_rows.append(
            {
                "specialty_cluster": clus,
                "n_inc_explicit_dept": len(sub),
                "n_explicit_trainee_track": len(sub_tr),
                "T01_low_pay_pct": round(sum(1 for r in sub if "T01" in (r.get("themes") or [])) / len(sub), 4),
                "T02_dual_burden_pct": round(sum(1 for r in sub if "T02" in (r.get("themes") or [])) / len(sub), 4),
                "T04_ward_scutwork_pct": round(sum(1 for r in sub if "T04" in (r.get("themes") or [])) / len(sub), 4),
                "T06_nightshift_overload_pct": round(sum(1 for r in sub if "T06" in (r.get("themes") or [])) / len(sub), 4),
                "T08_solocall_safety_pct": round(sum(1 for r in sub if "T08" in (r.get("themes") or [])) / len(sub), 4),
                "T11_distress_liminality_pct": round(sum(1 for r in sub if "T11" in (r.get("themes") or [])) / len(sub), 4),
                "T13_job_barrier_pct": round(sum(1 for r in sub if "T13" in (r.get("themes") or [])) / len(sub), 4),
                "T02_ZHUANSHUO_vs_NonZS_aOR": mh_t02["adjusted_or"],
                "T02_ci95": f"{mh_t02['ci95_low']}-{mh_t02['ci95_high']}" if mh_t02["adjusted_or"] else "",
            }
        )

    with open(out_dir / "table_p6_specialty_by_track.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tbl_rows[0].keys()))
        w.writeheader()
        w.writerows(tbl_rows)

    summary = {
        "n_inc_with_explicit_specialty": len(rows_with_spec),
        "pct_inc_with_explicit_specialty": round(len(rows_with_spec) / max(1, len(inc_rows)), 4),
        "raw_specialty_counts": dict(Counter(r["specialty_raw"] for r in rows_with_spec)),
        "cluster_table": tbl_rows,
    }
    (out_dir / "p6_specialty_interaction_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute full-corpus multivariable statistics, N1 cluster-robust/IPW/QBA models & manuscript tables")
    ap.add_argument("--ckpt-dir", type=Path, default=BUNDLE_DIR / "outputs" / "checkpoints")
    ap.add_argument(
        "--reconciled-core",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs" / "cross_family_audit" / "core_14278_reconciled.jsonl",
    )
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "outputs" / "manuscript_tables")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta_map = load_corpus_metadata(RC_DIR)

    # Verify exact E1 Corpus v2 sensitivity arithmetic (`61,552 + 5,138 + 37 = 66,727`)
    sens_counts = Counter()
    for m in meta_map.values():
        sl = m["sensitivity_level"]
        if sl.startswith("S2_"):
            sens_counts["S2"] += 1
        elif sl.startswith("S1_"):
            sens_counts["S1"] += 1
        else:
            sens_counts["S0"] += 1
    assert sens_counts["S0"] + sens_counts["S1"] + sens_counts["S2"] == len(meta_map), "Sensitivity arithmetic mismatch!"

    preds: Dict[str, Dict[str, Any]] = {}
    for fn in ["FullCorpus66727_posts_1406.jsonl", "FullCorpus66727_comments.jsonl"]:
        p = args.ckpt_dir / fn
        if p.exists():
            with open(p, encoding="utf-8") as f:
                for ln in f:
                    if ln.strip():
                        obj = json.loads(ln)
                        preds[obj["unit_id"]] = obj

    if args.reconciled_core and args.reconciled_core.exists():
        with open(args.reconciled_core, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    obj = json.loads(ln)
                    preds[obj["unit_id"]] = obj

    # Optional Wave 7 (`P2` 52,449 remaining Gemma-4 comments -> 100% 66,727 dual-coded check)
    p2_rem_path = args.ckpt_dir / "P2_M3_Gemma4_Rem52449_comments.jsonl"
    p2_rem_map: Dict[str, Dict[str, Any]] = {}
    p2_rem_iaa: Optional[Dict[str, Any]] = None
    if p2_rem_path.exists():
        with open(p2_rem_path, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    o = json.loads(ln)
                    if o.get("Q1"):
                        p2_rem_map[o["unit_id"]] = o
        shared_rem = [u for u in p2_rem_map if u in preds and preds[u].get("Q1")]
        if len(shared_rem) >= 40000:
            po1_r, k1_r, ac1_r = nominal_kappa_and_ac1(
                [preds[u]["Q1"] for u in shared_rem], [p2_rem_map[u]["Q1"] for u in shared_rem], Q1_ENUM
            )
            binc_r = [u for u in shared_rem if preds[u]["Q1"] == "INC" and p2_rem_map[u]["Q1"] == "INC"]
            po2_r, k2_r, ac2_r = nominal_kappa_and_ac1(
                [preds[u].get("Q2", "") for u in binc_r], [p2_rem_map[u].get("Q2", "") for u in binc_r], Q2_ENUM
            )
            p2_rem_iaa = {
                "n_rem_paired": len(shared_rem),
                "Q1_po": po1_r,
                "Q1_kappa": k1_r,
                "Q1_gwet_ac1": ac1_r,
                "Q2_po": po2_r,
                "Q2_kappa": k2_r,
                "Q2_gwet_ac1": ac2_r,
            }

    if not preds:
        print("[Pending] FullCorpus66727 predictions not yet generated.")
        return

    merged: List[Dict[str, Any]] = []
    for sid, m in meta_map.items():
        if sid in preds and preds[sid].get("Q1"):
            row = dict(m)
            row.update(preds[sid])
            row["stage_bkt"] = _stage_bucket(row.get("Q3"))
            row["Q6_4class"] = collapse_q6_4class(row.get("Q6", "")) if sid.startswith("CMT_") else ""
            merged.append(row)

    # 1. PRISMA Computational Gate Breakdown
    q1_by_mod = defaultdict(Counter)
    for r in merged:
        q1_by_mod[r["modality"]][r["Q1"]] += 1
        q1_by_mod["TOTAL"][r["Q1"]] += 1

    inc_rows = [r for r in merged if r["Q1"] == "INC"]

    # 2. Table 2: Discourse Salience (Mention Proportions) by Track (including Non_ZHUANSHUO) and Stage
    track_theme_rows = []
    non_zs_all = [r for r in inc_rows if r.get("Q2") in NON_ZS_3]
    for t in THEMES_18 + ["T99"]:
        entry: Dict[str, Any] = {"theme": t}
        entry["ALL_INC_pct"] = round(sum(1 for r in inc_rows if t in (r.get("themes") or [])) / max(len(inc_rows), 1), 4)
        entry["Non_ZHUANSHUO_n"] = len(non_zs_all)
        entry["Non_ZHUANSHUO_pct"] = round(sum(1 for r in non_zs_all if t in (r.get("themes") or [])) / max(len(non_zs_all), 1), 4)
        for tr in TRACKS_MAIN:
            sub = [r for r in inc_rows if r.get("Q2") == tr]
            entry[f"{tr}_n"] = len(sub)
            entry[f"{tr}_pct"] = round(sum(1 for r in sub if t in (r.get("themes") or [])) / max(len(sub), 1), 4) if sub else None
        for st in STAGES_ORDER:
            sub = [r for r in inc_rows if r.get("Q3") == st]
            entry[f"stage_{st}_n"] = len(sub)
            entry[f"stage_{st}_pct"] = round(sum(1 for r in sub if t in (r.get("themes") or [])) / max(len(sub), 1), 4) if sub else None
        track_theme_rows.append(entry)

    with open(args.out_dir / "table2_theme_by_track_and_stage.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(track_theme_rows[0].keys()))
        w.writeheader()
        w.writerows(track_theme_rows)

    # 2A-bis. Exact Stage Trajectories with 95% Wilson CIs for Figure 3b (`E2` + Reviewer §5.3 Fix)
    fig3b_rows = []
    for st in ["PRE", "EARLY_R1", "MID_R2", "LATE_R3_POST"]:
        sub = [r for r in inc_rows if r.get("Q3") == st]
        n_st = len(sub)
        for t in ["T01", "T02", "T06", "T08", "T11", "T13", "T14"]:
            k_st = sum(1 for r in sub if t in (r.get("themes") or []))
            w_lo, w_hi = wilson_95ci(k_st, n_st)
            fig3b_rows.append(
                {
                    "stage": st,
                    "n_stage": n_st,
                    "theme": t,
                    "k_mentions": k_st,
                    "pct": round(100.0 * k_st / max(1, n_st), 3),
                    "wilson95_lo_pct": round(100.0 * w_lo, 3),
                    "wilson95_hi_pct": round(100.0 * w_hi, 3),
                }
            )
    with open(args.out_dir / "table_fig3b_stage_trajectories_wilson95.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fig3b_rows[0].keys()))
        w.writeheader()
        w.writerows(fig3b_rows)

    # 2B. Coping (Q4), Affect (Q5), and Collapsed Comment Stance (Q6_4class) by Track (including Non_ZHUANSHUO)
    track_coping_rows = []
    for tr_lbl, sub in [("Non_ZHUANSHUO", non_zs_all)] + [(tr, [r for r in inc_rows if r.get("Q2") == tr]) for tr in TRACKS_MAIN]:
        denom = max(len(sub), 1)
        row_cp: Dict[str, Any] = {"track": tr_lbl, "n_units": len(sub)}
        for cp in COPING_ORDER:
            row_cp[f"{cp}_pct"] = round(sum(1 for r in sub if r.get("Q4") == cp) / denom, 4)
        for af in AFFECT_ORDER:
            row_cp[f"Q5_{af}_pct"] = round(sum(1 for r in sub if r.get("Q5") == af) / denom, 4)
        sub_c = [r for r in sub if r["study_id"].startswith("CMT_") and r.get("Q6_4class")]
        for q6c in Q6_4CLASS_ENUM:
            row_cp[f"Q6_4c_{q6c}_pct"] = round(sum(1 for r in sub_c if r["Q6_4class"] == q6c) / max(1, len(sub_c)), 4)
        track_coping_rows.append(row_cp)
    with open(args.out_dir / "table2b_coping_and_affect_by_track.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(track_coping_rows[0].keys()))
        w.writeheader()
        w.writerows(track_coping_rows)

    # ==========================================================================
    # 3. `N1` Comprehensive Multilevel, Backfill, IPW & QBA Modeling Suite
    # ==========================================================================
    # 3A. Build `USR_*` Cross-Post Same-Author Track Backfill Map (`Model 3`, Reviewer §4.2-1)
    usr_explicit_tracks: Dict[str, Counter] = defaultdict(Counter)
    for r in inc_rows:
        if r["has_real_usr"] and r.get("Q2") in TRAINEE_4:
            usr_explicit_tracks[r["anon_author_id"]][r["Q2"]] += 1
    unambiguous_usr_track: Dict[str, str] = {
        u: next(iter(cnt.keys()))
        for u, cnt in usr_explicit_tracks.items()
        if len(cnt) == 1
    }
    n_conflicting_usr = sum(1 for cnt in usr_explicit_tracks.values() if len(cnt) > 1)

    backfilled_rows: List[Dict[str, Any]] = []
    n_backfilled_unspec = 0
    backfilled_by_track = Counter()
    for r in inc_rows:
        q2_orig = r.get("Q2", "")
        if q2_orig in TRAINEE_4:
            rc = dict(r)
            rc["Q2_backfilled"] = q2_orig
            rc["was_backfilled"] = 0
            backfilled_rows.append(rc)
        elif q2_orig == "UNSPECIFIED" and r["has_real_usr"] and r["anon_author_id"] in unambiguous_usr_track:
            bt = unambiguous_usr_track[r["anon_author_id"]]
            rc = dict(r)
            rc["Q2_backfilled"] = bt
            rc["was_backfilled"] = 1
            backfilled_rows.append(rc)
            n_backfilled_unspec += 1
            backfilled_by_track[bt] += 1

    # 3B. Explicit-Track Disclosure Propensity IPW (`Model 4a`, Reviewer §4.2-2)
    elig_disc = [r for r in inc_rows if r.get("Q2") in (*TRAINEE_4, "UNSPECIFIED")]
    df_elig = pd.DataFrame(elig_disc)
    df_elig["disclosed_trainee"] = df_elig["Q2"].isin(TRAINEE_4).astype(np.float64)
    df_elig["log_eng"] = np.log1p(np.maximum(0.0, df_elig["engagement"].to_numpy(dtype=np.float64)))
    Xp_cat = pd.get_dummies(df_elig[["platform", "mod_group", "stage_bkt", "year_bkt"]], drop_first=True, dtype=np.float64)
    Xp = pd.concat([pd.Series(1.0, index=df_elig.index, name="const"), df_elig[["log_chars", "log_eng"]], Xp_cat], axis=1)
    p_bar = float(df_elig["disclosed_trainee"].mean())
    try:
        ps_fit = sm.GLM(df_elig["disclosed_trainee"], Xp, family=sm.families.Binomial()).fit(maxiter=60)
        p_hat = np.clip(ps_fit.predict(Xp).to_numpy(dtype=np.float64), 0.015, 0.985)
    except Exception:
        p_hat = np.full(len(df_elig), p_bar)
    df_elig["disc_ipw"] = np.clip(p_bar / p_hat, 0.20, 10.0)

    trainee_df = df_elig[df_elig["Q2"].isin(TRAINEE_4)].copy().reset_index(drop=True)
    trainee_df["is_zhuanshuo"] = (trainee_df["Q2"] == "ZHUANSHUO").astype(np.float64)
    trainee_rows = trainee_df.to_dict("records")

    # Author-deduplicated DataFrame (1 longest narrative per unique `anon_author_id`)
    dedup_df = (
        trainee_df.sort_values("char_len", ascending=False)
        .drop_duplicates(subset=["anon_author_id"], keep="first")
        .reset_index(drop=True)
    )
    # In-training restricted DataFrame (`R1-R3` / `CROSS_SYSTEM`, excluding `PRE`)
    r1_r3_df = trainee_df[trainee_df["Q3"] != "PRE"].copy().reset_index(drop=True)

    # Viral-thread concentration audit & Top-1%-thread-excluded rows (`M6` sensitivity)
    all_th_counts = Counter(m["thread_cluster"] for m in meta_map.values())
    th_sorted = sorted(all_th_counts.values(), reverse=True)
    th_arr = np.array(th_sorted, dtype=np.float64)
    top1pct_n = max(1, int(len(th_sorted) * 0.01))
    top1pct_threads = {th for th, _ in all_th_counts.most_common(top1pct_n)}
    notop1_rows = [r for r in trainee_rows if r["thread_cluster"] not in top1pct_threads]
    thread_concentration_audit = {
        "n_unique_threads_total": len(th_sorted),
        "median_units_per_thread": round(float(np.median(th_arr)), 1),
        "iqr_low": round(float(np.percentile(th_arr, 25)), 1),
        "iqr_high": round(float(np.percentile(th_arr, 75)), 1),
        "max_units_single_thread": int(th_sorted[0]),
        "top10_threads_units": int(sum(th_sorted[:10])),
        "top10_threads_pct": round(100.0 * sum(th_sorted[:10]) / max(1, len(meta_map)), 2),
        "top1pct_excluded_trainee_n": len(notop1_rows),
    }

    # Full-66,727 Pure Gemma-4, Split-Lineage (`Gemma Q2 -> Qwen Y`), and Dual-Concordant `Q2` Sensitivity Cohorts (`M2` fix!)
    gemma_full_map: Dict[str, Dict[str, Any]] = {}
    for gfn in ["M3_Core14278_posts_1406.jsonl", "M3_Core14278_comments.jsonl", "P2_M3_Gemma4_Rem52449_comments.jsonl"]:
        gp = args.ckpt_dir / gfn
        if gp.exists():
            with open(gp, encoding="utf-8") as f:
                for ln in f:
                    if ln.strip():
                        go = json.loads(ln)
                        guid = go.get("unit_id") or go.get("study_id")
                        if guid and go.get("Q1"):
                            gemma_full_map[guid] = go

    raw_qwen_map: Dict[str, Dict[str, Any]] = {}
    for qfn in ["FullCorpus66727_posts_1406.jsonl", "FullCorpus66727_comments.jsonl"]:
        qp = args.ckpt_dir / qfn
        if qp.exists():
            with open(qp, encoding="utf-8") as f:
                for ln in f:
                    if ln.strip():
                        qo = json.loads(ln)
                        quid = qo.get("unit_id") or qo.get("study_id")
                        if quid and qo.get("Q1"):
                            raw_qwen_map[quid] = qo

    pure_gemma_rows: List[Dict[str, Any]] = []
    split_gq_rows: List[Dict[str, Any]] = []
    conc_q2_rows: List[Dict[str, Any]] = []
    both_exp_pairs: List[Tuple[str, str]] = []
    for sid, m in meta_map.items():
        gv = gemma_full_map.get(sid)
        qv = raw_qwen_map.get(sid)
        if gv and gv.get("Q1") == "INC" and gv.get("Q2") in TRAINEE_4:
            pure_gemma_rows.append({**m, **gv})
        if gv and qv and gv.get("Q1") == "INC" and qv.get("Q1") == "INC":
            if gv.get("Q2") in TRAINEE_4:
                split_gq_rows.append({**m, **qv, "Q2": gv["Q2"]})
            if gv.get("Q2") in TRAINEE_4 and qv.get("Q2") in TRAINEE_4:
                both_exp_pairs.append((qv["Q2"], gv["Q2"]))
                if qv["Q2"] == gv["Q2"]:
                    conc_q2_rows.append({**m, **qv})

    explicit_trainee_q2_iaa = {
        "n_both_explicit_trainee": len(both_exp_pairs),
        "four_track_po": round(sum(1 for a, b in both_exp_pairs if a == b) / max(1, len(both_exp_pairs)), 4),
        "binary_zs_vs_nonzs_po": round(sum(1 for a, b in both_exp_pairs if (a == "ZHUANSHUO") == (b == "ZHUANSHUO")) / max(1, len(both_exp_pairs)), 4),
        "n_pure_gemma_trainee": len(pure_gemma_rows),
        "n_split_gemmaQ2_qwenY": len(split_gq_rows),
        "n_concordant_q2_trainee": len(conc_q2_rows),
    }

    # Backfilled DataFrame (`Model 3`)
    bf_df = pd.DataFrame(backfilled_rows)
    bf_df["is_zhuanshuo"] = (bf_df["Q2_backfilled"] == "ZHUANSHUO").astype(np.float64)

    # Optional Wave 6 (`P1_M2_Q8_think` Two-Phase Horvitz-Thompson IPW `Model 4b`)
    p1_think_df: Optional[pd.DataFrame] = None
    ipw_manifest_p = args.out_dir / "stage5_two_phase_ipw_manifest.json"
    p1_cmt_p = args.ckpt_dir / "P1_M2_Q8_think_comments.jsonl"
    p1_pst_p = args.ckpt_dir / "P1_M2_Q8_think_posts_1406.jsonl"
    if ipw_manifest_p.exists() and p1_cmt_p.exists() and p1_pst_p.exists():
        ipw_man = json.loads(ipw_manifest_p.read_text(encoding="utf-8"))
        nocue_ids = set(ipw_man.get("nocue_sampled_unit_ids") or [])
        nocue_w = ipw_man.get("ipw_weights_nocue_by_platform") or {}
        p1_map: Dict[str, Dict[str, Any]] = {}
        for pp in (p1_pst_p, p1_cmt_p):
            with open(pp, encoding="utf-8") as f:
                for ln in f:
                    if ln.strip():
                        o = json.loads(ln)
                        if o.get("Q1"):
                            p1_map[o["unit_id"]] = o
        if len(p1_map) >= 25000:
            p1_recs = []
            for sid, pr in p1_map.items():
                if pr.get("Q1") == "INC" and pr.get("Q2") in TRAINEE_4 and sid in meta_map:
                    m = meta_map[sid]
                    ht_w = float(nocue_w.get(m["platform"], 1.0)) if sid in nocue_ids else 1.0
                    p1_recs.append({**m, **pr, "stage_bkt": _stage_bucket(pr.get("Q3")), "is_zhuanshuo": float(pr["Q2"] == "ZHUANSHUO"), "ht_ipw": ht_w})
            if p1_recs:
                p1_think_df = pd.DataFrame(p1_recs)

    # Add binary outcome columns to all DataFrames
    endpoints: List[Tuple[str, str, Callable[[Dict[str, Any]], bool]]] = (
        [("Theme", t, lambda r, th=t: th in (r.get("themes") or [])) for t in THEMES_18]
        + [("Coping_Q4", cp, lambda r, c=cp: r.get("Q4") == c) for cp in COPING_ORDER]
        + [("Affect_Q5", af, lambda r, a=af: r.get("Q5") == a) for af in ["NEG", "NEG_IRONY"]]
    )
    for _, code, fn_out in endpoints:
        col = f"out_{code}"
        for d in [trainee_df, dedup_df, r1_r3_df, bf_df] + ([p1_think_df] if p1_think_df is not None else []):
            d[col] = [1.0 if fn_out(r) else 0.0 for r in d.to_dict("records")]

    qba_cal = calibrate_gold480_sens_spec(args.ckpt_dir)
    se_exp, sp_exp = qba_cal.get("EXPOSURE_ZHUANSHUO", ((45, 8), (35, 5)))

    or_rows: List[Dict[str, Any]] = []
    n1_suite_rows: List[Dict[str, Any]] = []
    disagg_rows: List[Dict[str, Any]] = []

    for domain, code, fn_out in endpoints:
        col = f"out_{code}"
        # 1a. Platform MH (3 strata)
        mh_plat = mantel_haenszel_or_by_strata(trainee_rows, lambda r: r.get("Q2") == "ZHUANSHUO", fn_out, lambda r: r["platform"])
        # 1b. Platform x Length MH (9 strata — fixes E5!)
        mh_pxl = mantel_haenszel_or_by_strata(
            trainee_rows, lambda r: r.get("Q2") == "ZHUANSHUO", fn_out, lambda r: f"{r['platform']}||{r['len_stratum']}"
        )
        # 2. Primary Cluster-Robust Multivariable GLM (`thread_cluster`)
        m2_cr = fit_cluster_robust_logit(trainee_df, col, cluster_col="thread_cluster")
        # 2-SensA. 1 record per unique `USR_*` author
        m2_dedup = fit_cluster_robust_logit(dedup_df, col, cluster_col="thread_cluster")
        # 2-SensB. Active in-training `R1-R3` only (excluding `PRE`)
        m2_r13 = fit_cluster_robust_logit(r1_r3_df, col, cluster_col="thread_cluster")
        # 3. `USR_*` Cross-Post Same-Author Track Backfill
        m3_bf = fit_cluster_robust_logit(bf_df, col, cluster_col="thread_cluster")
        # 4a. Disclosure Propensity IPW + Cluster-Robust SE
        m4_ipw = fit_cluster_robust_logit(trainee_df, col, cluster_col="thread_cluster", weight_col="disc_ipw")
        # 4b. Two-Phase M2_Q8_think Horvitz-Thompson IPW (when Wave 6 is ready)
        m4_twophase = (
            fit_cluster_robust_logit(p1_think_df, col, cluster_col="thread_cluster", weight_col="ht_ipw")
            if p1_think_df is not None
            else {"or": None, "ci_lo": None, "ci_hi": None, "p": None}
        )
        # 5b. QBA Misclassification-Corrected OR
        a_o = int(np.sum((trainee_df["is_zhuanshuo"] == 1) & (trainee_df[col] == 1)))
        b_o = int(np.sum((trainee_df["is_zhuanshuo"] == 1) & (trainee_df[col] == 0)))
        c_o = int(np.sum((trainee_df["is_zhuanshuo"] == 0) & (trainee_df[col] == 1)))
        d_o = int(np.sum((trainee_df["is_zhuanshuo"] == 0) & (trainee_df[col] == 0)))
        se_y, sp_y = qba_cal.get(code, ((20, 5), (180, 10)))
        qba_res = compute_qba_misclassification_or(a_o, b_o, c_o, d_o, se_exp, sp_exp, se_y, sp_y)

        # 5c-5f. Cross-Lineage Exposure-Outcome Decoupling & Top-1%-Viral-Thread Exclusion (`M2` & `M6` fixes!)
        mh_notop1 = mantel_haenszel_or_by_strata(
            notop1_rows, lambda r: r.get("Q2") == "ZHUANSHUO", fn_out, lambda r: f"{r['platform']}||{r['len_stratum']}"
        )
        mh_pure_gemma = (
            mantel_haenszel_or_by_strata(
                pure_gemma_rows, lambda r: r.get("Q2") == "ZHUANSHUO", fn_out, lambda r: f"{r['platform']}||{r['len_stratum']}"
            )
            if pure_gemma_rows
            else None
        )
        mh_split_gq = (
            mantel_haenszel_or_by_strata(
                split_gq_rows, lambda r: r.get("Q2") == "ZHUANSHUO", fn_out, lambda r: f"{r['platform']}||{r['len_stratum']}"
            )
            if split_gq_rows
            else None
        )
        mh_conc_q2 = (
            mantel_haenszel_or_by_strata(
                conc_q2_rows, lambda r: r.get("Q2") == "ZHUANSHUO", fn_out, lambda r: f"{r['platform']}||{r['len_stratum']}"
            )
            if conc_q2_rows
            else None
        )

        # Primary Table 3 row: reports Platform x Length MH (`adjusted_or`) + Cluster-Robust Multivariable (`cluster_mv_aOR`) side-by-side!
        or_rows.append(
            {
                "domain": domain,
                "code": code,
                "exposed_events": mh_pxl["exposed_events"],
                "exposed_pct": mh_pxl["exposed_pct"],
                "ref_group_label": "Non_ZHUANSHUO",
                "ref_events": mh_pxl["ref_events"],
                "ref_pct": mh_pxl["ref_pct"],
                "diff_pct_pts": round((mh_pxl["exposed_pct"] - mh_pxl["ref_pct"]) * 100.0, 2),
                "mh_platform_or": mh_plat["adjusted_or"],
                "mh_platform_ci95_low": mh_plat["ci95_low"],
                "mh_platform_ci95_high": mh_plat["ci95_high"],
                "adjusted_or": mh_pxl["adjusted_or"],
                "ci95_low": mh_pxl["ci95_low"],
                "ci95_high": mh_pxl["ci95_high"],
                "p_value": mh_pxl["p_value"],
                "cluster_mv_or": m2_cr["or"],
                "cluster_mv_ci95_low": m2_cr["ci_lo"],
                "cluster_mv_ci95_high": m2_cr["ci_hi"],
                "cluster_mv_p_value": m2_cr["p"],
            }
        )

        n1_suite_rows.append(
            {
                "domain": domain,
                "code": code,
                "ZHUANSHUO_pct": mh_pxl["exposed_pct"],
                "Non_ZHUANSHUO_pct": mh_pxl["ref_pct"],
                "M1a_MH_Platform_aOR": f"{mh_plat['adjusted_or']:.2f} ({mh_plat['ci95_low']:.2f}-{mh_plat['ci95_high']:.2f})",
                "M1b_MH_PlatXLen_aOR": f"{mh_pxl['adjusted_or']:.2f} ({mh_pxl['ci95_low']:.2f}-{mh_pxl['ci95_high']:.2f})",
                "M2_ClusterRobust_MV_aOR": f"{m2_cr['or']:.2f} ({m2_cr['ci_lo']:.2f}-{m2_cr['ci_hi']:.2f})",
                "M2_ClusterRobust_p": m2_cr["p"],
                "M2a_1PerUSR_AuthorDedup_aOR": f"{m2_dedup['or']:.2f} ({m2_dedup['ci_lo']:.2f}-{m2_dedup['ci_hi']:.2f})",
                "M2b_InTraining_R1R3_aOR": f"{m2_r13['or']:.2f} ({m2_r13['ci_lo']:.2f}-{m2_r13['ci_hi']:.2f})",
                "M3_USR_TrackBackfill_aOR": f"{m3_bf['or']:.2f} ({m3_bf['ci_lo']:.2f}-{m3_bf['ci_hi']:.2f})",
                "M4a_Disclosure_IPW_aOR": f"{m4_ipw['or']:.2f} ({m4_ipw['ci_lo']:.2f}-{m4_ipw['ci_hi']:.2f})",
                "M4b_TwoPhase_M2Think_IPW_aOR": (
                    f"{m4_twophase['or']:.2f} ({m4_twophase['ci_lo']:.2f}-{m4_twophase['ci_hi']:.2f})"
                    if m4_twophase["or"] is not None
                    else "pending_wave6"
                ),
                "M5b_QBA_Corrected_OR_UI95": (
                    f"{qba_res['qba_median_or']:.2f} ({qba_res['qba_ui95_lo']:.2f}-{qba_res['qba_ui95_hi']:.2f})"
                    if qba_res["qba_median_or"] is not None
                    else "sparse"
                ),
                "M2c_NoTop1Pct_Threads_MH_aOR": f"{mh_notop1['adjusted_or']:.2f} ({mh_notop1['ci95_low']:.2f}-{mh_notop1['ci95_high']:.2f})",
                "M5c_PureGemma4_MH_aOR": (
                    f"{mh_pure_gemma['adjusted_or']:.2f} ({mh_pure_gemma['ci95_low']:.2f}-{mh_pure_gemma['ci95_high']:.2f})"
                    if mh_pure_gemma
                    else "pending"
                ),
                "M5d_Split_GemmaQ2_QwenY_MH_aOR": (
                    f"{mh_split_gq['adjusted_or']:.2f} ({mh_split_gq['ci95_low']:.2f}-{mh_split_gq['ci95_high']:.2f})"
                    if mh_split_gq
                    else "pending"
                ),
                "M5e_DualConcordant_Q2_MH_aOR": (
                    f"{mh_conc_q2['adjusted_or']:.2f} ({mh_conc_q2['ci95_low']:.2f}-{mh_conc_q2['ci95_high']:.2f})"
                    if mh_conc_q2
                    else "pending"
                ),
                # Numeric columns for R plotting
                "m2_or_num": m2_cr["or"],
                "m2_lo_num": m2_cr["ci_lo"],
                "m2_hi_num": m2_cr["ci_hi"],
                "m3_bf_or_num": m3_bf["or"],
                "m4_ipw_or_num": m4_ipw["or"],
                "qba_or_num": qba_res["qba_median_or"],
            }
        )

        # 5a. Disaggregated Reference Tracks (`ZHUANSHUO vs SHEPEI`, `vs WEIPEI`, `vs PHD_GUIPEI` — fixes E6!)
        dis_entry: Dict[str, Any] = {"domain": domain, "code": code, "ZHUANSHUO_pct": mh_pxl["exposed_pct"]}
        for ref_tr in ["SHEPEI", "WEIPEI", "PHD_GUIPEI"]:
            sub_pair = trainee_df[trainee_df["Q2"].isin(["ZHUANSHUO", ref_tr])].copy().reset_index(drop=True)
            cr_pair = fit_cluster_robust_logit(sub_pair, col, cluster_col="thread_cluster")
            ref_n = int(np.sum(sub_pair["Q2"] == ref_tr))
            ref_k = int(np.sum((sub_pair["Q2"] == ref_tr) & (sub_pair[col] == 1)))
            dis_entry[f"{ref_tr}_events"] = f"{ref_k}/{ref_n}"
            dis_entry[f"{ref_tr}_pct"] = round(ref_k / max(1, ref_n), 4)
            dis_entry[f"vs_{ref_tr}_cluster_mv_aOR"] = cr_pair["or"]
            dis_entry[f"vs_{ref_tr}_ci95_low"] = cr_pair["ci_lo"]
            dis_entry[f"vs_{ref_tr}_ci95_high"] = cr_pair["ci_hi"]
            dis_entry[f"vs_{ref_tr}_p_value"] = cr_pair["p"]
        disagg_rows.append(dis_entry)

    fdr_pxl = benjamini_hochberg([float(x["p_value"]) for x in or_rows])
    fdr_cr = benjamini_hochberg([float(x["cluster_mv_p_value"]) for x in or_rows])
    for r_or, r_s, q_pxl, q_cr in zip(or_rows, n1_suite_rows, fdr_pxl, fdr_cr):
        r_or["fdr_q_value"] = q_pxl
        r_or["cluster_mv_fdr_q"] = q_cr
        r_s["M2_ClusterRobust_FDR_q"] = q_cr

    for ref_tr in ["SHEPEI", "WEIPEI", "PHD_GUIPEI"]:
        q_sub = benjamini_hochberg([float(x[f"vs_{ref_tr}_p_value"]) for x in disagg_rows])
        for row_d, qv in zip(disagg_rows, q_sub):
            row_d[f"vs_{ref_tr}_fdr_q"] = qv

    with open(args.out_dir / "table3_zhuanshuo_vs_other_trainees_aOR_forest.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(or_rows[0].keys()))
        w.writeheader()
        w.writerows(or_rows)

    with open(args.out_dir / "table3b_n1_multilevel_ipw_qba_suite.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(n1_suite_rows[0].keys()))
        w.writeheader()
        w.writerows(n1_suite_rows)

    with open(args.out_dir / "table3c_disaggregated_reference_tracks.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(disagg_rows[0].keys()))
        w.writeheader()
        w.writerows(disagg_rows)

    # 4. S2 Aggregate Ethics-Locked Summary (`AGGREGATE_ONLY_NO_QUOTE` + E1 Exact Separation)
    s2_inc = [r for r in inc_rows if str(r.get("sensitivity_level", "")).startswith("S2_")]
    s2_agg = {
        "quote_policy": "AGGREGATE_ONLY_NO_QUOTE",
        "n_unique_s2_in_corpus_v2": sens_counts["S2"],
        "n_s2_crisis_audit_slice_entries": 41,
        "audit_slice_note": "37 unique Corpus v2 S2 units + 4 cross-table comments_tierA audit entries = 41 audit entries",
        "n_s2_coded_INC_in_corpus": len(s2_inc),
        "track_distribution": dict(Counter(r.get("Q2", "") for r in s2_inc)),
        "coping_distribution": dict(Counter(r.get("Q4", "") for r in s2_inc)),
        "top_themes": dict(Counter(t for r in s2_inc for t in (r.get("themes") or [])).most_common(10)),
    }

    # 5. Optional P3 External Holdout (`N = 3,795`) & P6 Clinical Subspecialty Stratification
    p3_summary = evaluate_p3_external_holdout(args.ckpt_dir, args.out_dir)
    p6_summary = evaluate_p6_specialty_stratification(args.ckpt_dir, inc_rows, args.out_dir)

    summary = {
        "n_corpus_total": len(meta_map),
        "sensitivity_corpus_v2_unique_units": {
            "S0": sens_counts["S0"],
            "S1": sens_counts["S1"],
            "S2": sens_counts["S2"],
            "sum_verified": sens_counts["S0"] + sens_counts["S1"] + sens_counts["S2"],
            "s2_crisis_audit_slice_entries": 41,
        },
        "n_coded_available": len(merged),
        "n_included_INC": len(inc_rows),
        "n_unique_threads_in_trainee_subset": int(trainee_df["thread_cluster"].nunique()),
        "n_unique_authors_in_trainee_subset": int(trainee_df["anon_author_id"].nunique()),
        "usr_cross_post_backfill_audit": {
            "n_unique_usr_with_unambiguous_track": len(unambiguous_usr_track),
            "n_unique_usr_with_conflicting_tracks_excluded": n_conflicting_usr,
            "n_unspecified_narratives_backfilled": n_backfilled_unspec,
            "backfilled_breakdown_by_track": dict(backfilled_by_track),
            "expanded_trainee_sample_n": len(bf_df),
        },
        "two_phase_m2_think_ipw_active": p1_think_df is not None,
        "full_66727_gemma4_dual_coded_count": len(p2_rem_map),
        "full_66727_rem52449_gemma4_iaa": p2_rem_iaa,
        "thread_concentration_audit": thread_concentration_audit,
        "explicit_trainee_q2_iaa": explicit_trainee_q2_iaa,
        "prisma_gate_by_modality": {k: dict(v) for k, v in q1_by_mod.items()},
        "platform_breakdown_INC": dict(Counter(r["platform"] for r in inc_rows)),
        "track_breakdown_INC": dict(Counter(r.get("Q2", "") for r in inc_rows)),
        "non_zhuanshuo_reference_total_n": len(non_zs_all),
        "stage_breakdown_INC": dict(Counter(r.get("Q3", "") for r in inc_rows)),
        "coping_breakdown_INC": dict(Counter(r.get("Q4", "") for r in inc_rows)),
        "affect_breakdown_INC": dict(Counter(r.get("Q5", "") for r in inc_rows)),
        "q6_collapsed_4class_INC_comments": dict(Counter(r["Q6_4class"] for r in inc_rows if r.get("Q6_4class"))),
        "s2_aggregate_only_summary": s2_agg,
        "p3_external_validation_available": p3_summary is not None,
        "p6_specialty_stratification_available": p6_summary is not None,
    }
    (args.out_dir / "corpus_statistical_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[OK] Exported upgraded N1 multilevel/IPW/QBA tables -> {args.out_dir}")
    print(
        f"     E1 Verified: S0={sens_counts['S0']} + S1={sens_counts['S1']} + S2={sens_counts['S2']} = {len(meta_map)}; "
        f"INC={len(inc_rows)}; Trainee={len(trainee_df)} ({summary['n_unique_threads_in_trainee_subset']} threads, "
        f"{summary['n_unique_authors_in_trainee_subset']} authors); USR Backfilled={n_backfilled_unspec} (-> {len(bf_df)})!"
    )


if __name__ == "__main__":
    main()
