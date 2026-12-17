#!/usr/bin/env python3
"""Turbo-parallelized Parts 2, 5, 4 + Fixed RF-Cached scValue Oracle runner.
Writes each CSV atomically as soon as its part completes!
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import io
import math
import os
from pathlib import Path
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("NUMBA_NUM_THREADS", "4")
warnings.filterwarnings("ignore")

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.neighbors import KNeighborsClassifier

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from katana_atlas_worker import (
    ATLAS_LIST,
    EXT_MAP,
    certify_ville_martingale,
    compute_de_markers_sparse,
    eval_clustering_and_diagnostics,
    eval_spectral_error,
    eval_supervised_transfer,
    extract_raw_csr_and_obs,
    fit_predict_ridge,
    load_and_preprocess_atlas,
    marker_overlap,
)
from samplers_v5 import ALL_LABEL_FREE_SAMPLERS, ridge_leverage_scores, sample_rls


def atomic_write_csv(df: pd.DataFrame, path: Path):
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def run_parts245_scv(ds_key: str, root_dir: Path):
    data_dir = root_dir / "data"
    ext_dir = root_dir / "ext_data"
    out_dir = root_dir / "results" / "per_atlas"
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_and_preprocess_atlas(ds_key, data_dir)
    X = bundle["X_pca"]
    Xn = bundle["Xn"]
    labels_str = bundle["labels"]
    cl_ids = bundle["cl_ids"]
    donors = bundle["donors"]
    n, d = X.shape

    uniq_types, y_int, type_sizes = np.unique(labels_str, return_inverse=True, return_counts=True)
    K = len(uniq_types)
    freqs = type_sizes / float(n)
    rare_2pct_ids = np.where(freqs < 0.02)[0]
    rare_05pct_ids = np.where(freqs < 0.005)[0]
    common_ids = np.where(freqs >= 0.02)[0]
    top3_types = np.argsort(-type_sizes)[:3]
    rare_cell_mask = np.isin(y_int, rare_2pct_ids)

    rls_scores, lam_svd, _ = ridge_leverage_scores(X)
    q_rls = rls_scores / rls_scores.sum()
    top_lev_mask = q_rls >= np.quantile(q_rls, 0.90)

    G = (X.T @ X) / float(n)
    lam_gram = lam_svd / float(n)
    M_gram = G + lam_gram * np.eye(d)
    eig_w, eig_v = np.linalg.eigh(M_gram)
    M_inv_sqrt = (eig_v * (1.0 / np.sqrt(np.maximum(eig_w, 1e-15)))) @ eig_v.T
    X_whitened = X @ M_inv_sqrt
    G_white_target = M_inv_sqrt @ G @ M_inv_sqrt

    km_full = KMeans(n_clusters=K, n_init=5, random_state=0).fit(X)
    ref_full_centers = km_full.cluster_centers_
    ref_full_cost = float(((X - ref_full_centers[km_full.labels_]) ** 2).sum(axis=1).mean())

    # =========================================================================
    # 1. PART 2: Uniform-Leverage alpha-Shrinkage Path & 9-Atlas lambda Sweep
    # =========================================================================
    p2_path = out_dir / f"{ds_key}_alpha_and_lambda.csv"
    if p2_path.exists() and p2_path.stat().st_size > 50000:
        print(f"[Parts245:{ds_key}] Part 2 already complete ({p2_path.stat().st_size} bytes), skipping!", flush=True)
    else:
        t0 = time.perf_counter()
        print(f"[Parts245:{ds_key}] Starting Part 2 (alpha & lambda)...", flush=True)
        rows_al = []
        for alpha in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
            for law in ("successive", "pivotal", "iid"):
                for m in (250, 500, 1000, 2000):
                    if m >= n - 50:
                        continue
                    for sd in range(6):
                        sk = sample_rls(X, m, seed=sd, alpha=alpha, law=law, precomputed_rls=rls_scores, lam=lam_svd)
                        idx = sk.indices
                        spec_unw = eval_spectral_error(X_whitened, G_white_target, idx, sk.equal_weights)
                        spec_w = eval_spectral_error(X_whitened, G_white_target, idx, sk.unbiased_weights)
                        clus_m, near_pos = eval_clustering_and_diagnostics(
                            X, y_int, type_sizes, top3_types, top_lev_mask, rare_cell_mask,
                            ref_full_centers, ref_full_cost, idx, sk.hajek_weights, sd
                        )
                        sup_m = eval_supervised_transfer(
                            X, y_int, K, rare_2pct_ids, common_ids, idx, near_pos, sk.hajek_weights, lam_gram
                        )
                        sk_counts = np.bincount(y_int[idx], minlength=K)
                        rows_al.append({
                            "dataset": ds_key,
                            "sweep_type": "alpha_law_measure",
                            "alpha": alpha,
                            "law": law,
                            "lam_mult": 1.0,
                            "m": m,
                            "seed": sd,
                            "n_unique": int(len(np.unique(idx))),
                            "spec_err_unw": spec_unw,
                            "spec_err_w": spec_w,
                            "ari_unw_1nn": clus_m["ari_unw_1nn"],
                            "ari_w_1nn": clus_m["ari_w_1nn"],
                            "ari_w_ctr": clus_m["ari_w_ctr"],
                            "ari_wperm_ctr": clus_m["ari_wperm_ctr"],
                            "ari_wperm_1nn": clus_m["ari_wperm_1nn"],
                            "f1_heldout_1nn": sup_m["f1_heldout_1nn"],
                            "f1_heldout_ridge_unw": sup_m["f1_heldout_ridge_unw"],
                            "f1_heldout_ridge_w": sup_m["f1_heldout_ridge_w"],
                            "rare_recall_2pct": float((sk_counts[rare_2pct_ids] > 0).mean()) if len(rare_2pct_ids) > 0 else np.nan,
                            "tv_unw": 0.5 * float(np.abs(freqs - sk_counts / float(m)).sum()),
                            "tv_w": 0.5 * float(np.abs(freqs - np.bincount(y_int[idx], weights=sk.hajek_weights, minlength=K)).sum()),
                        })

        _, s_c, _ = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
        med2 = float(np.median(s_c) ** 2)
        for lam_mult in (0.01, 0.1, 0.5, 1.0, 2.0, 10.0, 100.0):
            rls_lam, _, _ = ridge_leverage_scores(X, lam=lam_mult * med2)
            for m in (250, 500, 1000):
                for sd in range(6):
                    sk = sample_rls(X, m, seed=sd, alpha=1.0, law="successive", precomputed_rls=rls_lam, lam=lam_mult * med2)
                    idx = sk.indices
                    nn1 = KNeighborsClassifier(n_neighbors=1).fit(X[idx], np.arange(len(idx)))
                    near_pos = nn1.predict(X)
                    sup_m = eval_supervised_transfer(
                        X, y_int, K, rare_2pct_ids, common_ids, idx, near_pos, sk.hajek_weights, lam_gram
                    )
                    sk_counts = np.bincount(y_int[idx], minlength=K)
                    rows_al.append({
                        "dataset": ds_key,
                        "sweep_type": "lambda_sensitivity",
                        "alpha": 1.0,
                        "law": "successive",
                        "lam_mult": lam_mult,
                        "m": m,
                        "seed": sd,
                        "n_unique": m,
                        "spec_err_unw": np.nan,
                        "spec_err_w": np.nan,
                        "ari_unw_1nn": np.nan,
                        "ari_w_1nn": np.nan,
                        "ari_w_ctr": np.nan,
                        "ari_wperm_ctr": np.nan,
                        "ari_wperm_1nn": np.nan,
                        "f1_heldout_1nn": sup_m["f1_heldout_1nn"],
                        "f1_heldout_ridge_unw": sup_m["f1_heldout_ridge_unw"],
                        "f1_heldout_ridge_w": sup_m["f1_heldout_ridge_w"],
                        "rare_recall_2pct": float((sk_counts[rare_2pct_ids] > 0).mean()) if len(rare_2pct_ids) > 0 else np.nan,
                        "tv_unw": 0.5 * float(np.abs(freqs - sk_counts / float(m)).sum()),
                        "tv_w": np.nan,
                    })
        atomic_write_csv(pd.DataFrame(rows_al), out_dir / f"{ds_key}_alpha_and_lambda.csv")
        print(f"[Parts245:{ds_key}] Saved Part 2 in {time.perf_counter()-t0:.1f}s", flush=True)

        # =========================================================================
    # 2. PART 5: Non-Vacuous Ville Prediction Certificates (Raw & Des Raj!)
    # =========================================================================
    p5_path = out_dir / f"{ds_key}_certificates.csv"
    if p5_path.exists() and p5_path.stat().st_size > 5000:
        print(f"[Parts245:{ds_key}] Part 5 already complete ({p5_path.stat().st_size} bytes), skipping!", flush=True)
    else:
        t5 = time.perf_counter()
        print(f"[Parts245:{ds_key}] Starting Part 5 (Ville Certificates)...", flush=True)
        J_cert = min(1024, n // 5)
        perm_c = np.random.default_rng(20261216).permutation(n)
        both_aug = np.column_stack([X[perm_c], np.ones(n, dtype=np.float64)])
        Z_q = both_aug[:J_cert]
        X_pool = both_aug[J_cert:]
        vocab_c, y_pool = np.unique(labels_str[perm_c[J_cert:]], return_inverse=True)
        y_q_truth = labels_str[perm_c[:J_cert]]
        K_c = len(vocab_c)
        n_pool, d_aug = X_pool.shape
        rare_c_mask = (np.bincount(y_pool, minlength=K_c) / float(n_pool)) < 0.02
        rare_q_flags = np.isin(y_q_truth, vocab_c[rare_c_mask])

        G_c = (X_pool.T @ X_pool) / float(n_pool)
        eigs_c = np.linalg.eigvalsh(G_c)
        lam_c = float(np.median(eigs_c[eigs_c > 0]))
        A_c = G_c + lam_c * np.eye(d_aug)
        lev_c = np.einsum("ij,ji->i", X_pool, np.linalg.solve(A_c, X_pool.T)) / float(n_pool)
        alpha_c = 0.9
        p_c = (1.0 - alpha_c) / float(n_pool) + alpha_c * (lev_c / lev_c.sum())
        p_c = p_c / p_c.sum()

        Y_pool_oh = np.eye(K_c, dtype=np.float64)[y_pool]
        H_c = (X_pool.T @ Y_pool_oh) / float(n_pool)
        Theta_c = np.linalg.solve(A_c, H_c)
        full_scores = Z_q @ Theta_c
        full_sorted = np.sort(full_scores, axis=1)
        gamma_q = full_sorted[:, -1] - full_sorted[:, -2]
        full_winner = np.argmax(full_scores, axis=1)

        eig_Ac, vec_Ac = np.linalg.eigh(A_c)
        Ac_inv_sqrt = (vec_Ac * (1.0 / np.sqrt(np.maximum(eig_Ac, 1e-15)))) @ vec_Ac.T
        Ac_sqrt = (vec_Ac * np.sqrt(np.maximum(eig_Ac, 1e-15))) @ vec_Ac.T
        Theta_AF = float(np.linalg.norm(Ac_sqrt @ Theta_c, ord="fro"))
        r_q = np.linalg.norm(Z_q @ Ac_inv_sqrt, axis=1)
        rho_alpha = float(np.max(lev_c / p_c))
        kappa_lam = float(np.max(np.linalg.eigvalsh(Ac_inv_sqrt @ G_c @ Ac_inv_sqrt)))
        rank_Gc = int(np.sum(eigs_c > 1e-12))

        X_white_c = X_pool @ Ac_inv_sqrt
        H_white_c = Ac_inv_sqrt @ H_c
        H_white_norm2 = float(np.sum(H_white_c ** 2))
        xw_norm2 = (X_white_c ** 2).sum(axis=1)
        ip_xh = np.einsum("ij,ij->i", X_white_c, H_white_c[:, y_pool].T)
        scale_np = float(n_pool) * p_c
        diff_frob2 = np.maximum(0.0, xw_norm2 / (scale_np ** 2) - 2.0 * ip_xh / scale_np + H_white_norm2)
        V_H = float(np.dot(p_c, diff_frob2))
        R_H = float(np.sqrt(np.max(diff_frob2)))

        BETS = np.array([0.1, 0.25, 0.5, 0.8], dtype=np.float64)
        FLOORS_MULT = np.array([0.0, 2.0, 4.0], dtype=np.float64)
        P_q = np.linalg.solve(A_c, Z_q.T).T
        floors_q = np.zeros((J_cert, len(FLOORS_MULT)), dtype=np.float64)
        norm_q = np.zeros((J_cert, len(FLOORS_MULT)), dtype=np.float64)
        for st in range(0, J_cert, 32):
            sl = slice(st, min(J_cert, st + 32))
            h_blk = np.abs(P_q[sl] @ X_pool.T) / (float(n_pool) * p_c)
            floors_q[sl] = (h_blk @ p_c)[:, None] * FLOORS_MULT
            for l_i in range(len(FLOORS_MULT)):
                norm_q[sl, l_i] = np.maximum(h_blk, floors_q[sl, l_i, None]) @ p_c

        cert_budgets = [m for m in (250, 500, 1000, 2000, 4000, 8000, 16000) if m <= n_pool - 100]
        cert_seeds = (31001, 31002, 31003, 31004, 31005)
        log_thresh = math.log(J_cert * max(K_c - 1, 1) * 3 * len(cert_seeds) / 0.05)

        rows_cert = []
        max_b = max(cert_budgets)
        for arm_name, law in (("iid_HH", "iid"), ("successive_raw", "wor"), ("successive_DesRaj", "wor")):
            for sd in cert_seeds:
                rng_c = np.random.default_rng(sd)
                if law == "iid":
                    draw = rng_c.choice(n_pool, size=max_b, replace=True, p=p_c).astype(np.int64)
                    mass_vec = np.zeros(max_b, dtype=np.float64)
                else:
                    keys = rng_c.exponential(scale=1.0, size=n_pool) / p_c
                    part = np.argpartition(keys, max_b)[:max_b]
                    draw = part[np.argsort(keys[part], kind="mergesort")].astype(np.int64)
                    mass_vec = p_c[draw]
                rem_vec = np.maximum(1.0 - np.r_[0.0, np.cumsum(mass_vec)[:-1]], 1e-15)
                h_mat = np.ascontiguousarray((P_q @ X_pool[draw].T) / (float(n_pool) * p_c[draw]))

                for m in cert_budgets:
                    s_idx = draw[:m]
                    if arm_name == "iid_HH":
                        w_fit = 1.0 / (m * float(n_pool) * p_c[s_idx])
                    elif arm_name == "successive_DesRaj":
                        t_ar = np.arange(1, m + 1, dtype=np.float64)
                        w_fit = (m - t_ar + rem_vec[:m] / p_c[s_idx]) / (m * float(n_pool))
                    else:
                        w_fit = np.full(m, 1.0 / m, dtype=np.float64)

                    XtW = X_pool[s_idx].T * w_fit
                    Theta_sk = np.linalg.solve(XtW @ X_pool[s_idx] + lam_c * np.eye(d_aug), XtW @ np.eye(K_c)[y_pool[s_idx]])
                    rank_sk = np.argsort(-(Z_q @ Theta_sk), axis=1, kind="stable")
                    pred_sk = rank_sk[:, 0]

                    ok_ville = certify_ville_martingale(
                        h_mat[:, :m], mass_vec[:m], rem_vec[:m], y_pool[s_idx],
                        rank_sk, floors_q, norm_q, BETS, log_thresh
                    )

                    dG = 0.025
                    dH = 0.025
                    L_log = math.log(2.0 * max(rank_Gc, 1) / dG)
                    b_quad = (2.0 / 3.0) * rho_alpha * L_log / float(m)
                    c_quad = 2.0 * rho_alpha * kappa_lam * L_log / float(m)
                    eps_v3 = 0.5 * (b_quad + math.sqrt(b_quad ** 2 + 4.0 * c_quad))
                    if eps_v3 < 1.0 and arm_name == "iid_HH":
                        eta_v3 = min(math.sqrt(V_H / (m * dH)), math.sqrt(V_H / m) + R_H * math.sqrt(2.0 * math.log(1.0 / dH) / m))
                        rad_v3 = (math.sqrt(2.0) * r_q / (1.0 - eps_v3)) * (eps_v3 * Theta_AF + eta_v3)
                        ok_v3 = gamma_q > rad_v3
                    else:
                        ok_v3 = np.zeros(J_cert, dtype=bool)

                    agree_sk = (pred_sk == full_winner)
                    rows_cert.append({
                        "dataset": ds_key,
                        "law": arm_name,
                        "m": m,
                        "seed": sd,
                        "n_queries": int(J_cert),
                        "n_rare_queries": int(rare_q_flags.sum()),
                        "emp_agree_count": int(agree_sk.sum()),
                        "emp_agree_frac": float(agree_sk.mean()),
                        "v3_spectral_eps": float(eps_v3),
                        "v3_cert_count": int(ok_v3.sum()),
                        "v3_cert_frac": float(ok_v3.mean()),
                        "ville_cert_count": int(ok_ville.sum()),
                        "ville_cert_frac": float(ok_ville.mean()),
                        "ville_rare_cert_count": int((ok_ville & rare_q_flags).sum()),
                        "ville_rare_cert_frac": float((ok_ville & rare_q_flags).sum() / max(int(rare_q_flags.sum()), 1)),
                        "ville_false_cert_count": int((ok_ville & (~agree_sk)).sum()),
                    })

        atomic_write_csv(pd.DataFrame(rows_cert), out_dir / f"{ds_key}_certificates.csv")
        print(f"[Parts245:{ds_key}] Saved Part 5 in {time.perf_counter()-t5:.1f}s", flush=True)

        # =========================================================================
    # 3. PART 4: Cross-Atlas External Query Transfer (All 9/9 Tissues!)
    # =========================================================================
    t4 = time.perf_counter()
    print(f"[Parts245:{ds_key}] Starting Part 4 (External Cross-Atlas)...", flush=True)
    rows_ext = []
    uniq_cl_src, y_src_cl = np.unique(cl_ids, return_inverse=True)
    K_cl = len(uniq_cl_src)
    cl_to_idx = {c: i for i, c in enumerate(uniq_cl_src)}
    src_cl_freqs = np.bincount(y_src_cl, minlength=K_cl) / float(n)
    rare_cl_ids = np.where(src_cl_freqs < 0.02)[0]
    ext_methods = ["Uniform", "RP+FPS", "GeoSketch", "Hopper", "Treehopper", "scSampler-B16", "KernelHerding", "SeuratV5-Lev", "RLS", "Coreset", "Coreset-FL"]

    for track_name, ext_fname, tissue_filter in EXT_MAP.get(ds_key, []):
        ext_path = ext_dir / ext_fname
        if not ext_path.exists():
            print(f"[Parts245:{ds_key}] External file missing: {ext_path}", flush=True)
            continue
        try:
            Xr_e, vn_e, obs_e = extract_raw_csr_and_obs(ext_path)
            if track_name == "bm_smartseq2" and "donor_id" in obs_e.columns:
                src_mice = set(np.unique(donors).tolist())
                def _canon_mouse(s: str) -> str:
                    parts = str(s).replace("_", "-").split("-")
                    if len(parts) == 3 and parts[1].isdigit() and parts[2] in ("M", "F"):
                        return f"{parts[0]}-{parts[2]}-{parts[1]}"
                    return str(s)
                canon_ext = np.array([_canon_mouse(x) for x in obs_e["donor_id"].astype(str).values])
                keep_disjoint = ~np.isin(canon_ext, list(src_mice))
                print(f"[Parts245:{ds_key}] bm_smartseq2 donor-disjoint filter kept {keep_disjoint.sum()}/{len(keep_disjoint)}", flush=True)
                Xr_e = Xr_e[keep_disjoint].tocsr()
                obs_e = obs_e.iloc[keep_disjoint].reset_index(drop=True)
            if tissue_filter is not None and "tissue" in obs_e.columns:
                tmask = obs_e["tissue"].astype(str).str.lower().str.contains(tissue_filter.lower()).values
                if tmask.sum() >= 100:
                    Xr_e = Xr_e[tmask].tocsr()
                    obs_e = obs_e.iloc[tmask].reset_index(drop=True)
            ext_cl = obs_e["cell_type_ontology_term_id"].astype(str).values
            shared_cl_strs = sorted(list(set(uniq_cl_src) & set(ext_cl)))
            if len(shared_cl_strs) < 2:
                print(f"[Parts245:{ds_key}] Track {track_name} has <2 shared CL classes ({len(shared_cl_strs)}), skipping.", flush=True)
                continue

            shared_mask_e = np.isin(ext_cl, shared_cl_strs)
            total_ext_cells = int(len(ext_cl))
            Xr_e = Xr_e[shared_mask_e].tocsr()
            ext_cl_eval = ext_cl[shared_mask_e]
            y_ext_cl = np.array([cl_to_idx[c] for c in ext_cl_eval], dtype=np.int64)
            shared_cl_int = np.array([cl_to_idx[c] for c in shared_cl_strs], dtype=np.int64)

            if len(y_ext_cl) > 50000:
                rng_e = np.random.default_rng(42)
                sub_e = rng_e.choice(len(y_ext_cl), size=50000, replace=False)
                Xr_e = Xr_e[sub_e].tocsr()
                y_ext_cl = y_ext_cl[sub_e]

            cps_e = np.asarray(Xr_e.sum(axis=1)).ravel().astype(np.float64)
            cps_e[cps_e == 0] = 1.0
            Xn_e = Xr_e.multiply((1e4 / cps_e)[:, None]).tocsr()
            Xn_e.data = np.log1p(Xn_e.data.astype(np.float64))
            del Xr_e

            gene_to_eidx = {g: i for i, g in enumerate(vn_e)}
            Xhvg_e = np.zeros((Xn_e.shape[0], len(bundle["hvg_genes"])), dtype=np.float64)
            present_src_cols = []
            present_ext_cols = []
            for s_col, g in enumerate(bundle["hvg_genes"]):
                e_col = gene_to_eidx.get(g)
                if e_col is not None:
                    present_src_cols.append(s_col)
                    present_ext_cols.append(e_col)
            if len(present_src_cols) > 0:
                Xhvg_e[:, present_src_cols] = Xn_e[:, present_ext_cols].toarray()
            del Xn_e

            Xsc_e = np.clip((Xhvg_e - bundle["hvg_mean"]) / bundle["hvg_std"], -10.0, 10.0)
            Z_ext = ((Xsc_e - bundle["pca_shift"]) @ bundle["pca_components"].T).astype(np.float64)
            del Xhvg_e, Xsc_e

            full_ext_1nn = KNeighborsClassifier(1).fit(X, y_src_cl).predict(Z_ext)
            full_ext_ridge = fit_predict_ridge(X, y_src_cl, K_cl, Z_ext, lam_gram)
            f1_ext_full_1nn = float(f1_score(y_ext_cl, full_ext_1nn, labels=shared_cl_int, average="macro", zero_division=0))
            f1_ext_full_ridge = float(f1_score(y_ext_cl, full_ext_ridge, labels=shared_cl_int, average="macro", zero_division=0))

            for m in (250, 500, 1000, 2000, 4000):
                if m >= n - 50:
                    continue
                for mname in ext_methods:
                    if mname == "Hopper" and m > 500:
                        continue
                    for sd in range(5):
                        sk = ALL_LABEL_FREE_SAMPLERS[mname](X, m, seed=sd, precomputed_rls=rls_scores, lam=lam_svd)
                        idx = sk.indices
                        p1 = KNeighborsClassifier(1).fit(X[idx], y_src_cl[idx]).predict(Z_ext)
                        nn5 = KNeighborsClassifier(min(5, m)).fit(X[idx], np.arange(m))
                        _, nb_pos = nn5.kneighbors(Z_ext)
                        sub_y = y_src_cl[idx][nb_pos]  # (N_ext, k5)
                        sub_w = sk.hajek_weights[nb_pos]  # (N_ext, k5)
                        vote_unw = np.zeros((len(Z_ext), K_cl), dtype=np.float64)
                        vote_w = np.zeros((len(Z_ext), K_cl), dtype=np.float64)
                        row_ar = np.arange(len(Z_ext))
                        for col_j in range(nb_pos.shape[1]):
                            np.add.at(vote_unw, (row_ar, sub_y[:, col_j]), 1.0)
                            np.add.at(vote_w, (row_ar, sub_y[:, col_j]), sub_w[:, col_j])
                        p5_unw = np.argmax(vote_unw, axis=1)
                        p5_w = np.argmax(vote_w, axis=1)
                        pr_unw = fit_predict_ridge(X[idx], y_src_cl[idx], K_cl, Z_ext, lam_gram, sample_weight=None)
                        pr_w = fit_predict_ridge(X[idx], y_src_cl[idx], K_cl, Z_ext, lam_gram, sample_weight=sk.hajek_weights)
                        _, _, f1_v, _ = precision_recall_fscore_support(y_ext_cl, p1, labels=shared_cl_int, zero_division=0)
                        rmask = np.isin(shared_cl_int, rare_cl_ids)
                        rows_ext.append({
                            "dataset": ds_key,
                            "external_track": track_name,
                            "n_ext_total": total_ext_cells,
                            "n_ext_evaluated": int(len(y_ext_cl)),
                            "n_shared_cl": int(len(shared_cl_int)),
                            "hvg_overlap": int(len(present_src_cols)),
                            "method": mname,
                            "m": m,
                            "seed": sd,
                            "f1_1nn": float(f1_v.mean()),
                            "rare_f1_1nn": float(f1_v[rmask].mean()) if rmask.any() else np.nan,
                            "f1_5nn": float(f1_score(y_ext_cl, p5_unw, labels=shared_cl_int, average="macro", zero_division=0)),
                            "f1_5nn_w": float(f1_score(y_ext_cl, p5_w, labels=shared_cl_int, average="macro", zero_division=0)),
                            "f1_ridge_unw": float(f1_score(y_ext_cl, pr_unw, labels=shared_cl_int, average="macro", zero_division=0)),
                            "f1_ridge_w": float(f1_score(y_ext_cl, pr_w, labels=shared_cl_int, average="macro", zero_division=0)),
                            "full_ref_f1_1nn": f1_ext_full_1nn,
                            "full_ref_f1_ridge": f1_ext_full_ridge,
                        })
            atomic_write_csv(pd.DataFrame(rows_ext), out_dir / f"{ds_key}_external_transfer.csv")
            print(f"[Parts245:{ds_key}] External track {track_name} saved (shared_CL={len(shared_cl_int)}, HVG={len(present_src_cols)})", flush=True)
        except Exception as exc:
            print(f"[Parts245:{ds_key}] External track {track_name} error: {exc}", flush=True)

    atomic_write_csv(pd.DataFrame(rows_ext), out_dir / f"{ds_key}_external_transfer.csv")
    print(f"[Parts245:{ds_key}] Saved Part 4 in {time.perf_counter()-t4:.1f}s", flush=True)

    # =========================================================================
    # 4. Fixed, RF-Cached Label-Aware Oracle scValue (Huang et al. 2025)
    # =========================================================================
    tsc = time.perf_counter()
    print(f"[Parts245:{ds_key}] Starting RF-cached scValue oracle...", flush=True)
    from scvalue import SCValue
    gt_de_markers = compute_de_markers_sparse(Xn, y_int, K, top_k=25, weights=None)
    obs_names = [str(i) for i in range(n)]
    adata_base = ad.AnnData(
        X=np.zeros((n, 1), dtype=np.float32),
        obs=pd.DataFrame({"cell_type": labels_str}, index=obs_names),
        obsm={"X_pca": X.astype(np.float32)},
    )

    rows_scv = []
    for sd in range(6):
        # Fit OOB Random Forest ONCE per seed with n_jobs=4 (matching PBS 4-CPU allocation, zero 48-thread thrash!),
        # then reuse exact dv_df across budgets m in {250, 500, 1000, 2000}!
        t_rf0 = time.perf_counter()
        sv0 = SCValue(adata=adata_base.copy(), sketch_size=250, use_rep="X_pca", cell_type_key="cell_type", n_trees=100, seed=sd)
        sv0.rf_model.n_jobs = 4
        with contextlib.redirect_stdout(io.StringIO()):
            dv_df = sv0.train_rf()
        rf_sec = time.perf_counter() - t_rf0

        for m in (250, 500, 1000, 2000):
            if m >= n - 50:
                continue
            t_sub0 = time.perf_counter()
            sv_m = SCValue(adata=adata_base.copy(), sketch_size=m, use_rep="X_pca", cell_type_key="cell_type", n_trees=100, seed=sd)
            sv_m.train_rf = lambda _dv=dv_df: _dv
            with contextlib.redirect_stdout(io.StringIO()):
                sub_ad = sv_m.value()
            tot_sec = rf_sec + (time.perf_counter() - t_sub0)

            idx = np.array([int(x) for x in sub_ad.obs_names], dtype=np.int64)
            idx = np.unique(idx)
            if len(idx) > m:
                idx = idx[:m]
            elif len(idx) < m:
                rem = np.setdiff1d(np.arange(n, dtype=np.int64), idx, assume_unique=True)
                idx = np.concatenate([idx, np.random.default_rng(sd).choice(rem, size=m - len(idx), replace=False)])

            w_eq = np.full(m, 1.0 / float(m), dtype=np.float64)
            spec_unw = eval_spectral_error(X_whitened, G_white_target, idx, w_eq)
            clus_m, near_pos = eval_clustering_and_diagnostics(
                X, y_int, type_sizes, top3_types, top_lev_mask, rare_cell_mask,
                ref_full_centers, ref_full_cost, idx, w_eq, sd
            )
            sup_m = eval_supervised_transfer(
                X, y_int, K, rare_2pct_ids, common_ids, idx, near_pos, w_eq, lam_gram
            )
            de_unw = compute_de_markers_sparse(Xn[idx], y_int[idx], K, top_k=25, weights=None)
            sk_counts = np.bincount(y_int[idx], minlength=K)
            row = {
                "dataset": ds_key,
                "stratum": "label_aware_oracle",
                "method": "scValue",
                "m": m,
                "seed": sd,
                "sample_sec": tot_sec,
                "spec_err_unw": spec_unw,
                "spec_err_w": spec_unw,
                "leiden_ari_unw": np.nan,
                "de_rare_top25_unw": marker_overlap(gt_de_markers, de_unw, rare_2pct_ids),
                "de_common_top25_unw": marker_overlap(gt_de_markers, de_unw, common_ids),
                "de_rare_top25_w": marker_overlap(gt_de_markers, de_unw, rare_2pct_ids),
                "de_common_top25_w": marker_overlap(gt_de_markers, de_unw, common_ids),
                "rare_recall_2pct": float((sk_counts[rare_2pct_ids] > 0).mean()) if len(rare_2pct_ids) > 0 else np.nan,
                "rare_recall_05pct": float((sk_counts[rare_05pct_ids] > 0).mean()) if len(rare_05pct_ids) > 0 else np.nan,
                "tv_unw": 0.5 * float(np.abs(freqs - sk_counts / float(m)).sum()),
                "tv_w": 0.5 * float(np.abs(freqs - sk_counts / float(m)).sum()),
                "ess_ratio": 1.0,
            }
            row.update(clus_m)
            row.update(sup_m)
            rows_scv.append(row)
        atomic_write_csv(pd.DataFrame(rows_scv), out_dir / f"{ds_key}_scvalue_oracle.csv")

    del Xn
    gc.collect()
    print(f"[Parts245:{ds_key}] Saved scValue oracle in {time.perf_counter()-tsc:.1f}s. ALL DONE!", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--atlas_idx", type=int, required=True)
    p.add_argument("--root_dir", type=str, default=os.environ.get("SCSKETCH_DATA_DIR", "./sc_sketch_data"))
    args = p.parse_args()
    run_parts245_scv(ATLAS_LIST[args.atlas_idx], Path(args.root_dir))
