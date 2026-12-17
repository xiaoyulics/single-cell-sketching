#!/usr/bin/env python3
"""Turbo-parallelized Part 1 runner (13 label-free samplers x 6 budgets x 10 seeds)
with atomic per-budget CSV checkpointing and zero scValue RF bottleneck.
"""
from __future__ import annotations

import argparse
import gc
import json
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

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, silhouette_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "code"))
from katana_atlas_worker import (
    ATLAS_LIST,
    compute_de_markers_sparse,
    eval_clustering_and_diagnostics,
    eval_leiden_ari,
    eval_spectral_error,
    eval_supervised_transfer,
    load_and_preprocess_atlas,
    marker_overlap,
)
from samplers_v5 import ALL_LABEL_FREE_SAMPLERS, ridge_leverage_scores, sample_coreset


def atomic_write_csv(df: pd.DataFrame, path: Path):
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def run_part1(ds_key: str, root_dir: Path, only_m: int | None = None, out_suffix: str = ""):
    data_dir = root_dir / "data"
    out_dir = root_dir / "results" / "per_atlas"
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_and_preprocess_atlas(ds_key, data_dir)
    X = bundle["X_pca"]
    Xn = bundle["Xn"]
    labels_str = bundle["labels"]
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

    rls_scores, lam_svd, deff = ridge_leverage_scores(X)
    q_rls = rls_scores / rls_scores.sum()
    top_lev_mask = q_rls >= np.quantile(q_rls, 0.90)

    G = (X.T @ X) / float(n)
    lam_gram = lam_svd / float(n)
    M_gram = G + lam_gram * np.eye(d)
    eig_w, eig_v = np.linalg.eigh(M_gram)
    M_inv_sqrt = (eig_v * (1.0 / np.sqrt(np.maximum(eig_w, 1e-15)))) @ eig_v.T
    X_whitened = X @ M_inv_sqrt
    G_white_target = M_inv_sqrt @ G @ M_inv_sqrt

    rng_probe = np.random.default_rng(0)
    probe_idx = rng_probe.choice(n, size=min(5000, n), replace=False)
    sil_5k = float(silhouette_score(X[probe_idx], y_int[probe_idx]))

    # Multi-seed full-data reference ARI/AMI across seeds 0..5 + seed 0 reference
    full_aris = []
    full_amis = []
    km_full0 = None
    for fsd in range(6):
        km_f = KMeans(n_clusters=K, n_init=5, random_state=fsd).fit(X)
        if fsd == 0:
            km_full0 = km_f
        full_aris.append(float(adjusted_rand_score(y_int, km_f.labels_)))
        full_amis.append(float(adjusted_mutual_info_score(y_int, km_f.labels_)))
    ref_full_centers = km_full0.cluster_centers_
    ref_full_cost = float(((X - ref_full_centers[km_full0.labels_]) ** 2).sum(axis=1).mean())

    print(f"[Part1:{ds_key}] Computing full-data DE reference across {Xn.shape[1]} genes...", flush=True)
    gt_de_markers = compute_de_markers_sparse(Xn, y_int, K, top_k=25, weights=None)

    summary_meta = {
        "dataset": ds_key,
        "n_cells": int(n),
        "n_features_total": int(Xn.shape[1]),
        "n_types": int(K),
        "n_rare_2pct": int(len(rare_2pct_ids)),
        "n_rare_05pct": int(len(rare_05pct_ids)),
        "n_donors": int(len(np.unique(donors))),
        "discreteness_silhouette": sil_5k,
        "full_kmeans_ari_seed0": full_aris[0],
        "full_kmeans_ari_mean6": float(np.mean(full_aris)),
        "full_kmeans_ari_sd6": float(np.std(full_aris, ddof=1)),
        "full_kmeans_ami_mean6": float(np.mean(full_amis)),
        "deff_median_ridge": deff,
        "max_leverage_mult": float(q_rls.max() * n),
        "top1pct_leverage_share": float(np.sort(q_rls)[::-1][: max(1, n // 100)].sum()),
        "top3_abundant_mass_share": float(freqs[top3_types].sum()),
    }
    with open(out_dir / f"{ds_key}_summary_meta.json", "w") as f:
        json.dump(summary_meta, f, indent=2)

    budgets = [m for m in (250, 500, 1000, 2000, 4000, 8000) if m < n - 50]
    if only_m is not None:
        budgets = [m for m in budgets if m == only_m]
    seeds = range(10)
    sampler_suite = dict(ALL_LABEL_FREE_SAMPLERS)
    sampler_suite["Coreset-NoGuard"] = lambda X_in, m_in, seed=0, **kw: sample_coreset(X_in, m_in, seed=seed, full_fl=False, guard=False)

    main_csv = out_dir / f"{ds_key}_main_multitask{out_suffix}.csv"
    done_m = set()
    if main_csv.exists() and main_csv.stat().st_size > 1000:
        prev_df = pd.read_csv(main_csv)
        done_m = set(prev_df["m"].unique().tolist())
        rows_main = prev_df.to_dict(orient="records")
        print(f"[Part1:{ds_key}] Resuming with already-saved budgets {sorted(done_m)} ({len(rows_main)} rows)", flush=True)
    else:
        rows_main = []
    t_p1 = time.perf_counter()
    for m in budgets:
        if m in done_m:
            continue
        t_m = time.perf_counter()
        for mname, s_fn in sampler_suite.items():
            # Unpartitioned O(nm) pure-Python Hopper & unsplit scSampler-B1 run at tight budgets m<=500;
            # official partitioned Treehopper & scSampler-B16 cover the full m=250..8000 curve!
            if mname in ("scSampler-B1", "Hopper") and m > 500:
                continue
            if mname in ("RP+FPS", "KernelHerding") and m > 4000:
                continue
            for sd in seeds:
                sk = s_fn(X, m, seed=sd, precomputed_rls=rls_scores, lam=lam_svd)
                idx = sk.indices
                w_eq = sk.equal_weights
                w_unb = sk.unbiased_weights
                w_haj = sk.hajek_weights

                spec_unw = eval_spectral_error(X_whitened, G_white_target, idx, w_eq)
                spec_w = eval_spectral_error(X_whitened, G_white_target, idx, w_unb)

                clus_metrics, near_pos = eval_clustering_and_diagnostics(
                    X, y_int, type_sizes, top3_types, top_lev_mask, rare_cell_mask,
                    ref_full_centers, ref_full_cost, idx, w_haj, sd
                )
                leiden_ari = eval_leiden_ari(X, y_int, idx, near_pos, sd) if (sd < 5 and m <= 4000) else np.nan

                sup_metrics = eval_supervised_transfer(
                    X, y_int, K, rare_2pct_ids, common_ids, idx, near_pos, w_haj, lam_gram
                )

                if m <= 4000 and sd < 6:
                    Xn_sub = Xn[idx]
                    y_sub = y_int[idx]
                    de_unw = compute_de_markers_sparse(Xn_sub, y_sub, K, top_k=25, weights=None)
                    de_rare_unw = marker_overlap(gt_de_markers, de_unw, rare_2pct_ids)
                    de_comm_unw = marker_overlap(gt_de_markers, de_unw, common_ids)
                    if not np.allclose(w_haj, w_eq):
                        de_w = compute_de_markers_sparse(Xn_sub, y_sub, K, top_k=25, weights=w_haj)
                        de_rare_w = marker_overlap(gt_de_markers, de_w, rare_2pct_ids)
                        de_comm_w = marker_overlap(gt_de_markers, de_w, common_ids)
                    else:
                        de_rare_w, de_comm_w = de_rare_unw, de_comm_unw
                else:
                    de_rare_unw = de_comm_unw = de_rare_w = de_comm_w = np.nan

                sk_counts = np.bincount(y_int[idx], minlength=K)
                f_hat_unw = sk_counts / float(m)
                f_hat_w = np.bincount(y_int[idx], weights=w_haj, minlength=K)
                tv_unw = 0.5 * float(np.abs(freqs - f_hat_unw).sum())
                tv_w = 0.5 * float(np.abs(freqs - f_hat_w).sum())
                rr_2pct = float((sk_counts[rare_2pct_ids] > 0).mean()) if len(rare_2pct_ids) > 0 else np.nan
                rr_05pct = float((sk_counts[rare_05pct_ids] > 0).mean()) if len(rare_05pct_ids) > 0 else np.nan
                ess_ratio = float(1.0 / (m * (w_haj ** 2).sum()))

                row = {
                    "dataset": ds_key,
                    "stratum": "label_free",
                    "method": mname,
                    "m": m,
                    "seed": sd,
                    "sample_sec": sk.elapsed_sec,
                    "spec_err_unw": spec_unw,
                    "spec_err_w": spec_w,
                    "leiden_ari_unw": leiden_ari,
                    "de_rare_top25_unw": de_rare_unw,
                    "de_common_top25_unw": de_comm_unw,
                    "de_rare_top25_w": de_rare_w,
                    "de_common_top25_w": de_comm_w,
                    "rare_recall_2pct": rr_2pct,
                    "rare_recall_05pct": rr_05pct,
                    "tv_unw": tv_unw,
                    "tv_w": tv_w,
                    "ess_ratio": ess_ratio,
                }
                row.update(clus_metrics)
                row.update(sup_metrics)
                rows_main.append(row)

        atomic_write_csv(pd.DataFrame(rows_main), main_csv)
        print(f"[Part1:{ds_key}] Saved m={m} in {time.perf_counter()-t_m:.1f}s (cum {time.perf_counter()-t_p1:.1f}s, rows={len(rows_main)})", flush=True)

    del Xn
    gc.collect()
    print(f"[Part1:{ds_key}] COMPLETED ALL BUDGETS!", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--atlas_idx", type=int, required=True)
    p.add_argument("--root_dir", type=str, default=os.environ.get("SCSKETCH_DATA_DIR", "./sc_sketch_data"))
    p.add_argument("--only_m", type=int, default=None)
    p.add_argument("--out_suffix", type=str, default="")
    args = p.parse_args()
    run_part1(ATLAS_LIST[args.atlas_idx], Path(args.root_dir), only_m=args.only_m, out_suffix=args.out_suffix)
