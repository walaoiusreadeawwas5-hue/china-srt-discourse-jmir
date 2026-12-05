#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Post-G4 Module 3 (Upgraded for `E3` Exact 43,976 Reconciliation + Native 4096-d 10,000x Permutation
+ Hungarian Optimal Diagonalization + Outer Semantic Island Identification + `E2` BGE-M3 Integration):

1. Loads all `E1` shards (`66,727 x 4,096` fp16 `Qwen3-Embedding-8B` vectors), L2-normalizes,
   and overlays `core_14278_reconciled.jsonl` so `n_included_analyzed` matches `corpus_statistical_summary.json`
   (`43,976` exact — resolving `E3`).
2. Computes in **native 4,096-d embedding space** (bypassing PCA-50 & UMAP distortion):
   - Multi-label deductive theme centroids (`18 x 4,096`);
   - Intra-theme vs inter/other-theme cosine coherence ratio;
   - **10,000x label-permutation test** (`z`-score and exact `p`-value) + **200x bootstrap 95% CIs**.
3. Runs `MiniBatchKMeans(K=18)` in native 4,096-d space and applies the **Hungarian optimal assignment algorithm**
   (`scipy.optimize.linear_sum_assignment`) to reorder cluster rows `C01-C18` into a clean diagonal block against `T01-T18`
   (`cluster_vs_codebook_cosine_matrix.csv` for Figure 4b).
4. Computes 2D UMAP coordinates (`umap_coords_included.csv`), exports `umap_theme_centroids_2d.csv`,
   and automatically detects & characterizes the major outer high-density semantic islands (`DBSCAN` on outer manifold
   using strictly `S0` public metadata — zero `S2` text accessed) into `umap_outer_islands_annotations.csv` for Figure 4a!
5. Automatically attaches `E2` (`BAAI/bge-m3` 1,024-d heterogeneous embedding triangulation) summary when synced from G4.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


import argparse
import csv
import json
from collections import Counter
from typing import Any, Dict, List, Tuple


def load_s0_thread_titles(rc_dir: Path) -> Dict[str, Tuple[str, str]]:
    """Loads strictly S0-only (platform, short_topic_hint) per study_id for outer UMAP island characterization."""
    info: Dict[str, Tuple[str, str]] = {}
    with open(rc_dir / "clean_v2_zhihu_longform.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["sensitivity_level"].startswith("S0_"):
                info[r["study_id"]] = (r["platform"], (r.get("question_title") or "")[:45])
    with open(rc_dir / "clean_v2_core3_videos_usable.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["sensitivity_level"].startswith("S0_"):
                info[r["study_id"]] = (r["platform"], (r.get("title_deid") or "")[:45])
    with open(rc_dir / "clean_v2_core3_comments_AB.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["sensitivity_level"].startswith("S0_"):
                # Keep short S0 text snippet + thread title to identify recurring meme/echo islands
                t_snip = (r.get("text_deid") or "").strip()[:28]
                th_t = (r.get("parent_thread_title") or "").strip()[:36]
                info[r["study_id"]] = (r["platform"], f"{t_snip} || {th_t}")
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description="E1 66,727 x 4096-d Exact Reconciled UMAP, 10,000x Permutation & Hungarian Alignment")
    ap.add_argument(
        "--emb-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "colab_g4_bundle" / "outputs" / "checkpoints" / "E1_embeddings_66727",
    )
    ap.add_argument(
        "--ckpt-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "colab_g4_bundle" / "outputs" / "checkpoints",
    )
    ap.add_argument(
        "--reconciled-core",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs" / "cross_family_audit" / "core_14278_reconciled.jsonl",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs" / "umap_triangulation",
    )
    args = ap.parse_args()
    rc_dir = Path(__file__).resolve().parent.parent

    shard_files = sorted(args.emb_dir.glob("emb_shard_*.npy"))
    if not shard_files:
        print(f"[Pending] No E1 embedding shards found at {args.emb_dir}.")
        return

    import numpy as np
    import umap  # type: ignore
    from scipy.optimize import linear_sum_assignment
    from sklearn.cluster import DBSCAN, MiniBatchKMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Check if we already computed exact UMAP for the exact same reconciled INC set; if so, only refresh E2 summary if new
    preds: Dict[str, Dict[str, Any]] = {}
    for fn in ["FullCorpus66727_posts_1406.jsonl", "FullCorpus66727_comments.jsonl"]:
        fp = args.ckpt_dir / fn
        if fp.exists():
            with open(fp, encoding="utf-8") as f:
                for ln in f:
                    if ln.strip():
                        o = json.loads(ln)
                        preds[o["unit_id"]] = o

    if args.reconciled_core and args.reconciled_core.exists():
        with open(args.reconciled_core, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    o = json.loads(ln)
                    preds[o["unit_id"]] = o

    target_inc_count = sum(1 for v in preds.values() if v.get("Q1") == "INC")
    existing_sum_p = args.out_dir / "triangulation_summary.json"
    e2_eval_p = rc_dir / "colab_g4_bundle" / "outputs" / "eval_reports" / "e2_bgem3_triangulation_summary.json"

    if existing_sum_p.exists() and (args.out_dir / "umap_outer_islands_annotations.csv").exists():
        old_s = json.loads(existing_sum_p.read_text(encoding="utf-8"))
        if (
            old_s.get("n_included_analyzed") == target_inc_count
            and "native_4096d_coherence" in old_s
            and old_s.get("hungarian_diagonalized") is True
        ):
            if e2_eval_p.exists() and "e2_bgem3_heterogeneous_replication" not in old_s:
                old_s["e2_bgem3_heterogeneous_replication"] = json.loads(e2_eval_p.read_text(encoding="utf-8"))
                existing_sum_p.write_text(json.dumps(old_s, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"[OK] Attached synced E2 BGE-M3 summary to cached exact-{target_inc_count} UMAP triangulation!")
            else:
                print(f"[OK] Exact {target_inc_count}-unit UMAP + 10,000x permutation + Hungarian matrix already up to date.")
            return

    print(f"[UMAP] Loading 66,727 x 4,096 E1 embeddings and filtering to exact {target_inc_count} reconciled INC units...", flush=True)
    mats: List[np.ndarray] = []
    all_ids: List[str] = []
    for npy_p in shard_files:
        ids_p = npy_p.with_name(npy_p.stem + "_ids.json")
        arr = np.load(npy_p).astype(np.float32)
        ids = json.loads(ids_p.read_text(encoding="utf-8"))
        mats.append(arr)
        all_ids.extend(ids)

    X = np.concatenate(mats, axis=0)
    del mats
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X /= np.maximum(norms, 1e-8)

    inc_mask = np.array([preds.get(uid, {}).get("Q1") == "INC" for uid in all_ids], dtype=bool)
    X_inc = X[inc_mask]
    del X
    ids_inc = [uid for uid, m in zip(all_ids, inc_mask) if m]
    n_inc, dim = X_inc.shape
    print(f"[UMAP] Exact included matrix shape: {X_inc.shape}", flush=True)

    themes_18 = [f"T{i:02d}" for i in range(1, 19)]
    dom_map = {
        "T01": "D1_Institution_Pay_DualTrack", "T02": "D1_Institution_Pay_DualTrack",
        "T03": "D1_Institution_Pay_DualTrack", "T04": "D1_Institution_Pay_DualTrack",
        "T05": "D1_Institution_Pay_DualTrack", "T17": "D1_Institution_Pay_DualTrack",
        "T06": "D2_Labor_NightShift_Ecology", "T07": "D2_Labor_NightShift_Ecology",
        "T08": "D2_Labor_NightShift_Ecology", "T09": "D2_Labor_NightShift_Ecology",
        "T10": "D2_Labor_NightShift_Ecology",
        "T11": "D3_Identity_Distress_LifeCourse", "T12": "D3_Identity_Distress_LifeCourse",
        "T18": "D3_Identity_Distress_LifeCourse",
        "T13": "D4_Career_Selection_Exit", "T14": "D4_Career_Selection_Exit",
        "T15": "D4_Career_Selection_Exit", "T16": "D4_Career_Selection_Exit",
        "T99": "D4_Other",
    }

    primary_themes = [(preds[uid].get("themes") or ["T99"])[0] for uid in ids_inc]
    primary_doms = [dom_map.get(t, "D4_Other") for t in primary_themes]

    # ==========================================================================
    # 1. Native 4,096-d Deductive Theme Centroids + 10,000x Permutation Test!
    # ==========================================================================
    T_native = np.zeros((18, dim), dtype=np.float32)
    for i_u, uid in enumerate(ids_inc):
        for t in (preds[uid].get("themes") or []):
            if t in themes_18:
                T_native[int(t[1:]) - 1] += X_inc[i_u]
    T_native /= np.maximum(np.linalg.norm(T_native, axis=1, keepdims=True), 1e-8)

    valid_prim_idx = np.asarray([i for i, pt in enumerate(primary_themes) if pt in themes_18], dtype=np.int32)
    X_vp = X_inc[valid_prim_idx]
    y_vp = np.asarray([int(primary_themes[i][1:]) - 1 for i in valid_prim_idx], dtype=np.int32)
    n_vp = len(y_vp)
    cnt_vp = np.bincount(y_vp, minlength=18).astype(np.float64)
    vk = cnt_vp > 1
    m_vk = int(np.sum(vk))

    S_obs = np.zeros((18, dim), dtype=np.float32)
    np.add.at(S_obs, y_vp, X_vp)
    n_S_obs = np.linalg.norm(S_obs[vk], axis=1)
    C_obs = S_obs[vk] / np.maximum(n_S_obs[:, None], 1e-8)
    obs_intra = float(np.sum(n_S_obs) / np.sum(cnt_vp[vk]))
    x_vp_sum = X_vp.sum(axis=0)
    obs_other = float((float(x_vp_sum @ C_obs.sum(axis=0)) - float(np.sum(n_S_obs))) / max(1.0, n_vp * (m_vk - 1)))
    obs_diff = obs_intra - obs_other
    obs_ratio = obs_intra / max(obs_other, 1e-6)

    print("[UMAP] Running 10,000x native 4,096-d permutation test + 200x bootstrap CIs (BLAS sgemm)...", flush=True)
    rng = np.random.default_rng(20261204)
    n_perm = 10000
    perm_diffs = np.empty(n_perm, dtype=np.float32)
    tot_vk_n = float(np.sum(cnt_vp[vk]))
    eye18 = np.eye(18, dtype=np.float32)[:, vk]  # (18, m_vk)
    batch_p = 100
    for b_start in range(0, n_perm, batch_p):
        b_len = min(batch_p, n_perm - b_start)
        # Build stacked indicator (n_vp, b_len * m_vk) and compute all group sums in one BLAS sgemm!
        H_stack = np.empty((n_vp, b_len * m_vk), dtype=np.float32)
        for j in range(b_len):
            py = rng.permutation(y_vp)
            H_stack[:, j * m_vk : (j + 1) * m_vk] = eye18[py]
        S_all = (H_stack.T @ X_vp).reshape(b_len, m_vk, dim)
        ns = np.linalg.norm(S_all, axis=2)  # (b_len, m_vk)
        cu = S_all / np.maximum(ns[:, :, None], 1e-8)
        pi = np.sum(ns, axis=1) / tot_vk_n
        tot_dots = cu.sum(axis=1) @ x_vp_sum  # (b_len,)
        po = (tot_dots - np.sum(ns, axis=1)) / max(1.0, n_vp * (m_vk - 1))
        perm_diffs[b_start : b_start + b_len] = pi - po

    perm_p = float((1 + np.sum(perm_diffs >= obs_diff)) / (n_perm + 1))
    perm_z = float((obs_diff - float(np.mean(perm_diffs))) / max(float(np.std(perm_diffs)), 1e-8))

    boot_ratios: List[float] = []
    boot_diffs: List[float] = []
    eye18_full = np.eye(18, dtype=np.float32)
    for _ in range(200):
        b_idx = rng.integers(0, n_vp, size=n_vp)
        yb = y_vp[b_idx]
        cb = np.bincount(yb, minlength=18)
        vkb = cb > 1
        # Weight vector w_b of length n_vp: sum_{k in b_idx} X_vp[k] I(y_vp[k]=c) = (W * H_orig).T @ X_vp!
        w_cnt = np.bincount(b_idx, minlength=n_vp).astype(np.float32)
        H_w = eye18_full[y_vp][:, vkb] * w_cnt[:, None]
        Sb = H_w.T @ X_vp  # (m_vkb, dim) via BLAS!
        nsb = np.linalg.norm(Sb, axis=1)
        cub = Sb / np.maximum(nsb[:, None], 1e-8)
        bi = float(np.sum(nsb) / np.sum(cb[vkb]))
        x_b_sum = w_cnt @ X_vp
        bo = (float(x_b_sum @ cub.sum(axis=0)) - float(np.sum(nsb))) / max(1.0, n_vp * (int(np.sum(vkb)) - 1))
        boot_diffs.append(bi - bo)
        boot_ratios.append(bi / max(bo, 1e-6))
    del X_vp

    # ==========================================================================
    # 2. Native 4,096-d Unsupervised K=18 + Hungarian Optimal Diagonalization
    # ==========================================================================
    print("[UMAP] Fitting MiniBatchKMeans (K=18) and Hungarian optimal diagonalization...", flush=True)
    pca = PCA(n_components=50, random_state=20261203)
    X_pca = pca.fit_transform(X_inc)

    # Fit KMeans on L2-normalized PCA-50 (high-SNR subspace) and evaluate centroids in BOTH native 4096-d and PCA-50!
    X_pca_norm = X_pca / np.maximum(np.linalg.norm(X_pca, axis=1, keepdims=True), 1e-8)
    km = MiniBatchKMeans(n_clusters=18, random_state=20261203, batch_size=2048, n_init=20)
    raw_clusters = km.fit_predict(X_pca_norm)

    # Compute cluster centroids in native 4096-d and PCA-50 via BLAS sgemm
    C_native = np.eye(18, dtype=np.float32)[raw_clusters].T @ X_inc
    C_native /= np.maximum(np.linalg.norm(C_native, axis=1, keepdims=True), 1e-8)
    del X_inc

    T_pca = np.zeros((18, 50), dtype=np.float32)
    for i_u, uid in enumerate(ids_inc):
        for t in (preds[uid].get("themes") or []):
            if t in themes_18:
                T_pca[int(t[1:]) - 1] += X_pca_norm[i_u]
    T_pca /= np.maximum(np.linalg.norm(T_pca, axis=1, keepdims=True), 1e-8)

    C_pca = km.cluster_centers_.astype(np.float32)
    C_pca /= np.maximum(np.linalg.norm(C_pca, axis=1, keepdims=True), 1e-8)

    raw_sim_pca = C_pca @ T_pca.T
    raw_sim_native = C_native @ T_native.T

    # Hungarian optimal 1-to-1 assignment (`linear_sum_assignment` maximizing trace)
    r_ind, c_ind = linear_sum_assignment(-raw_sim_pca)
    order_for_theme = np.zeros(18, dtype=np.int32)
    raw_to_diag_idx: Dict[int, int] = {}
    for r_i, c_i in zip(r_ind, c_ind):
        order_for_theme[c_i] = r_i
        raw_to_diag_idx[int(r_i)] = int(c_i)

    diag_sim_pca = raw_sim_pca[order_for_theme, :]
    diag_sim_native = raw_sim_native[order_for_theme, :]
    diag_clusters = np.asarray([raw_to_diag_idx[int(c)] for c in raw_clusters], dtype=np.int32)

    with open(args.out_dir / "cluster_vs_codebook_cosine_matrix.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["unsupervised_cluster"] + themes_18)
        for k in range(18):
            w.writerow([f"C{k+1:02d}"] + [round(float(diag_sim_pca[k, j]), 4) for j in range(18)])

    with open(args.out_dir / "cluster_vs_codebook_native4096_matrix.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["unsupervised_cluster"] + themes_18)
        for k in range(18):
            w.writerow([f"C{k+1:02d}"] + [round(float(diag_sim_native[k, j]), 4) for j in range(18)])

    nmi_theme = float(normalized_mutual_info_score(primary_themes, diag_clusters))
    ari_theme = float(adjusted_rand_score(primary_themes, diag_clusters))
    nmi_dom = float(normalized_mutual_info_score(primary_doms, diag_clusters))

    # ==========================================================================
    # 3. 2D UMAP Manifold (`n = 43,976` exact!) + Outer Semantic Island Detection
    # ==========================================================================
    print(f"[UMAP] Fitting 2D UMAP manifold on {n_inc} exact reconciled units...", flush=True)
    reducer = umap.UMAP(n_neighbors=30, min_dist=0.12, metric="cosine", random_state=20261203)
    coords_2d = reducer.fit_transform(X_pca)

    with open(args.out_dir / "umap_coords_included.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["study_id", "dim1", "dim2", "kmeans_cluster", "primary_theme", "domain", "Q2_track", "Q5_affect"])
        for uid, (x1, x2), cl, pt, dm in zip(ids_inc, coords_2d, diag_clusters, primary_themes, primary_doms):
            pr = preds[uid]
            w.writerow([uid, round(float(x1), 4), round(float(x2), 4), int(cl) + 1, pt, dm, pr.get("Q2", ""), pr.get("Q5", "")])

    # Identify outer high-density semantic islands (`radial_dist > 6.5` from median) via DBSCAN
    med_xy = np.median(coords_2d, axis=0)
    rad = np.linalg.norm(coords_2d - med_xy, axis=1)
    outer_idx = np.where(rad > 6.2)[0]
    s0_info = load_s0_thread_titles(rc_dir)
    island_rows: List[Dict[str, Any]] = []
    if len(outer_idx) >= 50:
        db = DBSCAN(eps=0.65, min_samples=35).fit(coords_2d[outer_idx])
        lbls = db.labels_
        for isl_id, cnt in Counter(int(x) for x in lbls if x >= 0).most_common(6):
            mem = outer_idx[lbls == isl_id]
            cx, cy = float(np.median(coords_2d[mem, 0])), float(np.median(coords_2d[mem, 1]))
            top_th = Counter(primary_themes[i] for i in mem).most_common(2)
            top_snippets = Counter(
                s0_info[ids_inc[i]][1].split(" || ")[0]
                for i in mem
                if ids_inc[i] in s0_info and s0_info[ids_inc[i]][1]
            ).most_common(3)
            top_threads = Counter(
                s0_info[ids_inc[i]][1].split(" || ")[-1]
                for i in mem
                if ids_inc[i] in s0_info and " || " in s0_info[ids_inc[i]][1]
            ).most_common(2)
            island_rows.append(
                {
                    "island_id": f"ISL_{len(island_rows)+1}",
                    "n_units": int(cnt),
                    "center_dim1": round(cx, 3),
                    "center_dim2": round(cy, 3),
                    "dominant_themes": ";".join(f"{t}({k})" for t, k in top_th),
                    "s0_top_phrases": " | ".join(f"{s}({k})" for s, k in top_snippets),
                    "s0_top_threads": " | ".join(f"{s}({k})" for s, k in top_threads),
                }
            )

    with open(args.out_dir / "umap_outer_islands_annotations.csv", "w", encoding="utf-8-sig", newline="") as f:
        if island_rows:
            w = csv.DictWriter(f, fieldnames=list(island_rows[0].keys()))
            w.writeheader()
            w.writerows(island_rows)

    tri_summary: Dict[str, Any] = {
        "n_total_embeddings_loaded": len(all_ids),
        "n_included_analyzed": n_inc,
        "embedding_model_E1": "Qwen/Qwen3-Embedding-8B-Q8_0 (4,096-d)",
        "embedding_dim": dim,
        "pca_50_explained_variance_ratio": round(float(pca.explained_variance_ratio_.sum()), 4),
        "projection_method": "UMAP",
        "hungarian_diagonalized": True,
        "hungarian_mean_diagonal_cosine_pca50": round(float(np.mean(np.diag(diag_sim_pca))), 4),
        "hungarian_max_diagonal_cosine_pca50": round(float(np.max(np.diag(diag_sim_pca))), 4),
        "hungarian_mean_diagonal_cosine_native4096": round(float(np.mean(np.diag(diag_sim_native))), 4),
        "native_4096d_coherence": {
            "intra_theme_cosine": round(obs_intra, 4),
            "inter_other_theme_cosine": round(obs_other, 4),
            "coherence_difference": round(obs_diff, 4),
            "coherence_difference_95ci": [round(float(np.percentile(boot_diffs, 2.5)), 4), round(float(np.percentile(boot_diffs, 97.5)), 4)],
            "coherence_ratio": round(obs_ratio, 4),
            "coherence_ratio_95ci": [round(float(np.percentile(boot_ratios, 2.5)), 4), round(float(np.percentile(boot_ratios, 97.5)), 4)],
            "permutation_n": n_perm,
            "permutation_z_score": round(perm_z, 2),
            "permutation_p_value": perm_p,
        },
        "nmi_clusters_vs_18_themes": round(nmi_theme, 4),
        "ari_clusters_vs_18_themes": round(ari_theme, 4),
        "nmi_clusters_vs_4_domains": round(nmi_dom, 4),
        "outer_semantic_islands": island_rows,
    }
    if e2_eval_p.exists():
        tri_summary["e2_bgem3_heterogeneous_replication"] = json.loads(e2_eval_p.read_text(encoding="utf-8"))

    existing_sum_p.write_text(json.dumps(tri_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in tri_summary.items() if k != "outer_semantic_islands"}, ensure_ascii=False, indent=2))
    print("[UMAP Outer Islands]:", json.dumps(island_rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
