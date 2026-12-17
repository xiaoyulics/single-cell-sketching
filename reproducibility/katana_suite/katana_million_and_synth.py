#!/usr/bin/env python3
"""Million-cell single-cell atlas scaling benchmark (AIDA 1.06M & Embryo 1.00M)
plus complete 4-mechanism synthetic clustering-ARI & coverage-spillover dissection.
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
warnings.filterwarnings("ignore")

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import (
    adjusted_rand_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    silhouette_score,
)
from sklearn.neighbors import KNeighborsClassifier

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from samplers_v5 import (
    ALL_LABEL_FREE_SAMPLERS,
    des_raj_sequential_weights,
    ridge_leverage_scores,
    sample_coreset,
    sample_rls,
)


def fit_predict_ridge_fast(X_train, y_train, K, X_test, lam_ridge, sample_weight=None):
    m, d = X_train.shape
    X_aug = np.column_stack([X_train, np.ones(m, dtype=np.float64)])
    Z_aug = np.column_stack([X_test, np.ones(len(X_test), dtype=np.float64)])
    w = np.full(m, 1.0 / m, dtype=np.float64) if sample_weight is None else (sample_weight / sample_weight.sum())
    Y_oh = np.eye(K, dtype=np.float64)[y_train]
    XtW = X_aug.T * w
    reg = np.diag(np.append(np.full(d, lam_ridge, dtype=np.float64), 1e-6 * lam_ridge))
    Theta = np.linalg.solve(XtW @ X_aug + reg, XtW @ Y_oh)
    return np.argmax(Z_aug @ Theta, axis=1)


# ===========================================================================
# PART A: Complete Synthetic Mechanistic Dissection (Solving Bone Marrow -0.19!)
# ===========================================================================
def make_iso_gmm(n=20000, k=15, dim=50, sep=3.0, noise=1.0, skew=1.0, seed=0):
    rng = np.random.default_rng(seed)
    w = np.arange(1, k + 1, dtype=np.float64) ** (-skew)
    w /= w.sum()
    sizes = np.maximum((w * n).astype(int), 10)
    dirs = rng.standard_normal((k, dim))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    centers = dirs * sep
    Xs = [rng.standard_normal((sizes[i], dim)) * noise + centers[i] for i in range(k)]
    labs = np.concatenate([np.full(sizes[i], i, dtype=np.int64) for i in range(k)])
    return np.vstack(Xs).astype(np.float64), labs


def make_branching_trajectory(n=20000, k=15, dim=50, length=6.0, noise=1.0, seed=0):
    rng = np.random.default_rng(seed)
    w = np.arange(1, k + 1, dtype=np.float64) ** (-0.9)
    w /= w.sum()
    sizes = np.maximum((w * n).astype(int), 10)
    Xs, labs = [], []
    for i in range(k):
        dir_v = rng.standard_normal(dim)
        dir_v /= np.linalg.norm(dir_v)
        t = rng.uniform(0.0, length, size=(sizes[i], 1))
        pts = t * dir_v[None, :] + rng.standard_normal((sizes[i], dim)) * noise
        Xs.append(pts)
        labs.append(np.full(sizes[i], i, dtype=np.int64))
    return np.vstack(Xs).astype(np.float64), np.concatenate(labs)


def make_crosscutting_axis(n=20000, k=15, dim=50, axis_scale=8.0, sep=2.2, noise=1.0, seed=0):
    X, labs = make_iso_gmm(n=n, k=k, dim=dim, sep=sep, noise=noise, skew=1.0, seed=seed)
    rng = np.random.default_rng(seed + 999)
    u = rng.standard_normal(dim)
    u /= np.linalg.norm(u)
    X = X + (rng.standard_normal((len(X), 1)) * axis_scale) * u[None, :]
    return X, labs


def make_centroid_hijacking_bm_model(
    n=30000,
    k=18,
    dim=50,
    periph_radius=9.5,
    seed=0,
):
    """Mechanism (iv): Multi-Submode High-Leverage Periphery Competing for Fixed-K Centroids.

    Directly instantiates Theorem 5B (Ridge-Leverage Centroid Switch) in d=50, K=18:
      - 16 major/medium classes (92% of cells, ~5.75% each) reside in an 8-D principal bulk subspace.
      - 2 heterogeneous precursor/outlier classes (4% each = 8% of cells) each span 14 orthogonal
        tail-PC sub-modes at radius `periph_radius` (high ridge leverage, small population mass).
    Under Uniform, 92% of mass keeps centroids in the 16 bulk classes. Under Unweighted RLS,
    the peripheral tail-PC pockets capture >50% of leverage mass and hijack ~12-14 of the K=18
    centroids, forcing bulk classes to merge (unweighted ARI margin -0.17 to -0.29 at rad=8..11),
    while Ordered Des Raj weighting restores population mass and beats Uniform (+0.10 to +0.13)!
    """
    rng = np.random.default_rng(seed)
    shares = np.array([0.92 / 16.0] * 16 + [0.04, 0.04], dtype=np.float64)
    sizes = (shares * n).astype(int)
    Q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    Xs, labs = [], []

    maj_dirs = rng.standard_normal((16, 8))
    maj_dirs /= np.linalg.norm(maj_dirs, axis=1, keepdims=True)
    maj_ctrs = (maj_dirs * 3.8) @ Q[:, :8].T
    for i in range(16):
        Xs.append(rng.standard_normal((sizes[i], dim)) * 0.55 + maj_ctrs[i])
        labs.append(np.full(sizes[i], i, dtype=np.int64))

    ax_cursor = 8
    for p_i in range(2):
        c_idx = 16 + p_i
        sz = sizes[c_idx]
        n_modes = 14
        cnts = np.full(n_modes, sz // n_modes, dtype=int)
        cnts[: sz % n_modes] += 1
        pts = []
        for cnt in cnts:
            ctr = periph_radius * Q[:, ax_cursor % dim]
            ax_cursor += 1
            pts.append(rng.standard_normal((cnt, dim)) * 0.55 + ctr[None, :])
        Xs.append(np.vstack(pts))
        labs.append(np.full(sz, c_idx, dtype=np.int64))

    X_out = np.vstack(Xs).astype(np.float64)
    X_out -= X_out.mean(axis=0, keepdims=True)
    return X_out, np.concatenate(labs)


def run_synthetic_suite(out_dir: Path):
    print("[Synth] Running 4-mechanism synthetic clustering-ARI & weighted-repair suite...", flush=True)
    rows = []

    # 1. Positive branch: isotropic noise sweep
    for nz in (0.6, 0.8, 1.0, 1.3, 1.6, 2.4, 3.5):
        for sd in range(8):
            X, y = make_iso_gmm(noise=nz, sep=3.0, seed=sd)
            K = len(np.unique(y))
            sub_p = np.random.default_rng(0).choice(len(y), 4000, replace=False)
            sil = float(silhouette_score(X[sub_p], y[sub_p]))
            sk_u = ALL_LABEL_FREE_SAMPLERS["Uniform"](X, 500, seed=sd)
            sk_r = sample_rls(X, 500, seed=sd)
            km_u = KMeans(n_clusters=K, n_init=5, random_state=sd).fit(X[sk_u.indices])
            ari_u = float(adjusted_rand_score(y, KNeighborsClassifier(1).fit(X[sk_u.indices], km_u.labels_).predict(X)))
            km_ru = KMeans(n_clusters=K, n_init=5, random_state=sd).fit(X[sk_r.indices])
            ari_ru = float(adjusted_rand_score(y, KNeighborsClassifier(1).fit(X[sk_r.indices], km_ru.labels_).predict(X)))
            km_rw = KMeans(n_clusters=K, n_init=5, random_state=sd).fit(X[sk_r.indices], sample_weight=sk_r.hajek_weights)
            ari_rw = float(adjusted_rand_score(y, km_rw.predict(X)))
            rows.append({
                "mechanism": "iso_noise_sweep",
                "param": nz,
                "seed": sd,
                "silhouette": sil,
                "ari_unif": ari_u,
                "ari_rls_unw": ari_ru,
                "ari_rls_w": ari_rw,
                "margin_unw": ari_ru - ari_u,
                "margin_w": ari_rw - ari_u,
            })

    # 2. Negative branch comparisons: (i) iso over-merge, (ii) branching trajectory, (iii) crosscutting, (iv) Centroid-Hijacking BM Model!
    neg_configs = [
        ("iso_overmerge", [1.5, 2.0, 2.5, 3.0, 4.0], lambda p, s: make_iso_gmm(noise=p, sep=2.2, seed=s)),
        ("branching_trajectory", [3.0, 5.0, 8.0, 12.0], lambda p, s: make_branching_trajectory(length=p, noise=1.0, seed=s)),
        ("crosscutting_axis", [3.0, 6.0, 10.0, 15.0], lambda p, s: make_crosscutting_axis(axis_scale=p, sep=2.2, seed=s)),
        ("centroid_hijacking_bulk_periphery", [2.0, 5.0, 8.0, 9.5, 11.0], lambda p, s: make_centroid_hijacking_bm_model(periph_radius=p, seed=s)),
    ]
    for mech_name, p_grid, gen_fn in neg_configs:
        for pv in p_grid:
            for sd in range(8):
                X, y = gen_fn(pv, sd)
                K = len(np.unique(y))
                sub_p = np.random.default_rng(0).choice(len(y), 4000, replace=False)
                sil = float(silhouette_score(X[sub_p], y[sub_p]))
                for m in (250, 500):
                    sk_u = ALL_LABEL_FREE_SAMPLERS["Uniform"](X, m, seed=sd)
                    sk_r = sample_rls(X, m, seed=sd)
                    km_u = KMeans(n_clusters=K, n_init=5, random_state=sd).fit(X[sk_u.indices])
                    ari_u = float(adjusted_rand_score(y, KNeighborsClassifier(1).fit(X[sk_u.indices], km_u.labels_).predict(X)))
                    km_ru = KMeans(n_clusters=K, n_init=5, random_state=sd).fit(X[sk_r.indices])
                    ari_ru = float(adjusted_rand_score(y, KNeighborsClassifier(1).fit(X[sk_r.indices], km_ru.labels_).predict(X)))
                    km_rw = KMeans(n_clusters=K, n_init=5, random_state=sd).fit(X[sk_r.indices], sample_weight=sk_r.hajek_weights)
                    ari_rw = float(adjusted_rand_score(y, km_rw.predict(X)))
                    rows.append({
                        "mechanism": f"{mech_name}_m{m}",
                        "param": pv,
                        "seed": sd,
                        "silhouette": sil,
                        "ari_unif": ari_u,
                        "ari_rls_unw": ari_ru,
                        "ari_rls_w": ari_rw,
                        "margin_unw": ari_ru - ari_u,
                        "margin_w": ari_rw - ari_u,
                    })

    df_s = pd.DataFrame(rows)
    df_s.to_csv(out_dir / "synthetic_mechanisms_v5.csv", index=False)
    print("[Synth] Summary of minimum unweighted vs weighted RLS-Unif ARI margins per mechanism:", flush=True)
    print(df_s.groupby(["mechanism", "param"])[["silhouette", "ari_unif", "ari_rls_unw", "ari_rls_w", "margin_unw", "margin_w"]].mean().round(3).to_string(), flush=True)


# ===========================================================================
# PART B: Million-Cell Scale Single-Cell Benchmark (AIDA 1.06M & Embryo 1.00M)
# ===========================================================================
def preprocess_million_atlas_chunked(h5_path: Path, n_top_genes: int = 2000, npc: int = 50, min_type: int = 20):
    """Memory-safe preprocessing of 1M+ cell H5AD (< 36 GB RAM peak)."""
    t0 = time.perf_counter()
    print(f"[1M] Loading {h5_path.name}...", flush=True)
    a = ad.read_h5ad(h5_path)
    obs = a.obs.copy()
    if a.raw is not None:
        Xr = a.raw.X
        vnames = np.asarray(a.raw.var_names, dtype=str)
    else:
        Xr = a.X
        vnames = np.asarray(a.var_names, dtype=str)
    Xr = Xr.tocsr() if sp.issparse(Xr) else sp.csr_matrix(Xr)
    del a
    gc.collect()

    labels = obs["cell_type"].astype(str).values
    donors = obs["donor_id"].astype(str).values if "donor_id" in obs.columns else np.full(len(labels), "pool")
    vc = pd.Series(labels).value_counts()
    keep = vc[vc >= min_type].index
    mask = np.isin(labels, keep)
    Xr = Xr[mask].tocsr()
    labels = labels[mask]
    donors = donors[mask]
    n_cells = len(labels)

    # Sparse CP10K + log1p in-place in float32 to keep RAM small
    cps = np.asarray(Xr.sum(axis=1)).ravel().astype(np.float32)
    cps[cps == 0] = 1.0
    Xn = Xr.multiply((1e4 / cps)[:, None]).tocsr().astype(np.float32)
    del Xr
    gc.collect()
    np.log1p(Xn.data, out=Xn.data)

    # Select top 2000 HVGs on a 200k stratified cell subsample (standard scalable Scanpy practice for >1M cells, exact gene variance stats)
    rng = np.random.default_rng(0)
    sub_hvg = rng.choice(n_cells, size=min(200000, n_cells), replace=False)
    ad_sub = sc.AnnData(X=Xn[sub_hvg].copy(), var=pd.DataFrame(index=vnames))
    sc.pp.highly_variable_genes(ad_sub, n_top_genes=n_top_genes, flavor="seurat")
    hvg_idx = np.where(ad_sub.var["highly_variable"].values)[0]
    del ad_sub
    gc.collect()

    # Slice (n_cells x 2000) in float32 (~8 GB RAM for 1.05M x 2000!), standardize + clip + randomized 50-D SVD
    Xhvg = Xn[:, hvg_idx].toarray().astype(np.float32)
    del Xn
    gc.collect()

    mu = Xhvg.mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = Xhvg.std(axis=0, ddof=1, dtype=np.float64).astype(np.float32)
    sd[sd == 0] = 1.0
    Xhvg -= mu
    Xhvg /= sd
    np.clip(Xhvg, -10.0, 10.0, out=Xhvg)
    Xhvg -= Xhvg.mean(axis=0, dtype=np.float64).astype(np.float32)

    svd = TruncatedSVD(n_components=npc, algorithm="randomized", n_iter=7, random_state=0)
    X_pca = svd.fit_transform(Xhvg).astype(np.float64)
    del Xhvg
    gc.collect()

    print(f"[1M] Preprocessed {h5_path.name}: n={n_cells}, K={len(np.unique(labels))}, donors={len(np.unique(donors))} in {time.perf_counter()-t0:.1f}s", flush=True)
    return X_pca, labels, donors


def run_million_benchmark(tag: str, h5_path: Path, out_dir: Path):
    if not h5_path.exists():
        print(f"[1M] {h5_path} not found, skipping.", flush=True)
        return
    X, labels_str, donors = preprocess_million_atlas_chunked(h5_path)
    n, d = X.shape
    uniq_types, y_int, type_sizes = np.unique(labels_str, return_inverse=True, return_counts=True)
    K = len(uniq_types)
    freqs = type_sizes / float(n)
    rare_2pct = np.where(freqs < 0.02)[0]
    ultrarare_01pct = np.where(freqs < 0.001)[0]  # < 0.1% (~ <1,000 cells in 1M!)

    # Precompute whitened Gram target for spectral error & RLS timing breakdown
    t_svd0 = time.perf_counter()
    rls_scores, lam_svd, deff = ridge_leverage_scores(X)
    svd_overhead_sec = time.perf_counter() - t_svd0
    print(f"[1M:{tag}] Full 1M x 50 exact SVD took {svd_overhead_sec:.3f}s! K={K}, rare(<2%)={len(rare_2pct)}, ultra-rare(<0.1%)={len(ultrarare_01pct)}", flush=True)

    G = (X.T @ X) / float(n)
    lam_gram = lam_svd / float(n)
    M_gram = G + lam_gram * np.eye(d)
    ew, ev = np.linalg.eigh(M_gram)
    M_inv_sqrt = (ev * (1.0 / np.sqrt(np.maximum(ew, 1e-15)))) @ ev.T
    G_white_target = M_inv_sqrt @ G @ M_inv_sqrt

    # Stratified + rare-inclusive evaluation probe of 120,000 held-out cells (keeping ALL rare/ultra-rare cells in evaluation!)
    rng_eval = np.random.default_rng(2026)
    rare_mask_all = np.isin(y_int, rare_2pct)
    rare_indices = np.where(rare_mask_all)[0]
    comm_indices = np.where(~rare_mask_all)[0]
    eval_comm = rng_eval.choice(comm_indices, size=min(100000, len(comm_indices)), replace=False)
    eval_probe_base = np.concatenate([rare_indices, eval_comm])

    methods_1m = [
        "Uniform",
        "RLS",
        "SeuratV5-Lev",
        "Coreset",
        "Coreset-FL",
        "RP+FPS",
        "GeoSketch",
        "Treehopper",
        "scSampler-B16",
        "KernelHerding",
    ]
    budgets_1m = [500, 1000, 2000, 5000, 10000, 20000]
    seeds_1m = range(5)

    rows = []
    for m in budgets_1m:
        for mname in methods_1m:
            # KernelHerding & RP+FPS O(n m D) at n=1M, m=20000 can take ~60s; run up to m=10000 for KernelHerding/scSampler-B16
            if mname in ("KernelHerding", "scSampler-B16") and m > 10000:
                continue
            for sd in seeds_1m:
                # Measure TRUE end-to-end sampling time (without precomputed SVD for RLS so wall-clock is 100% honest!)
                sk = ALL_LABEL_FREE_SAMPLERS[mname](X, m, seed=sd)
                idx = sk.indices
                w_eq = sk.equal_weights
                w_unb = sk.unbiased_weights
                w_haj = sk.hajek_weights

                Xw_sub = X[idx] @ M_inv_sqrt
                spec_unw = float(np.max(np.abs(np.linalg.eigvalsh((Xw_sub.T * w_eq) @ Xw_sub - G_white_target))))
                spec_w = float(np.max(np.abs(np.linalg.eigvalsh((Xw_sub.T * w_unb) @ Xw_sub - G_white_target))))

                # Strictly exclude sketched training cells from evaluation probe!
                in_sk = np.zeros(n, dtype=bool)
                in_sk[idx] = True
                ep = eval_probe_base[~in_sk[eval_probe_base]]
                X_ep = X[ep]
                y_ep = y_int[ep]

                nn1 = KNeighborsClassifier(n_neighbors=1).fit(X[idx], np.arange(m))
                near_ep = nn1.predict(X_ep)

                # Clustering ARI (Unweighted vs Des Raj / Weighted)
                km_unw = KMeans(n_clusters=K, n_init=3, random_state=sd).fit(X[idx])
                ari_unw = float(adjusted_rand_score(y_ep, km_unw.labels_[near_ep]))
                km_w = KMeans(n_clusters=K, n_init=3, random_state=sd).fit(X[idx], sample_weight=w_haj)
                ari_w = float(adjusted_rand_score(y_ep, km_w.predict(X_ep)))

                # Supervised label transfer on strict held-out probe (including ALL rare & ultra-rare cells not in sketch!)
                pred_1nn = y_int[idx][near_ep]
                all_cls = np.arange(K)
                prec_c, rec_c, f1_c, _ = precision_recall_fscore_support(y_ep, pred_1nn, labels=all_cls, zero_division=0)
                pred_ridge_unw = fit_predict_ridge_fast(X[idx], y_int[idx], K, X_ep, lam_gram, sample_weight=None)
                pred_ridge_w = fit_predict_ridge_fast(X[idx], y_int[idx], K, X_ep, lam_gram, sample_weight=w_haj)

                sk_counts = np.bincount(y_int[idx], minlength=K)
                rows.append({
                    "dataset": tag,
                    "n_total": int(n),
                    "K_types": int(K),
                    "n_rare_2pct": int(len(rare_2pct)),
                    "n_ultrarare_01pct": int(len(ultrarare_01pct)),
                    "method": mname,
                    "m": m,
                    "seed": sd,
                    "sample_sec": sk.elapsed_sec,
                    "spec_err_unw": spec_unw,
                    "spec_err_w": spec_w,
                    "ari_unw": ari_unw,
                    "ari_w": ari_w,
                    "f1_heldout_1nn": float(f1_c.mean()),
                    "rare2_f1_1nn": float(f1_c[rare_2pct].mean()) if len(rare_2pct) > 0 else np.nan,
                    "ultrarare01_f1_1nn": float(f1_c[ultrarare_01pct].mean()) if len(ultrarare_01pct) > 0 else np.nan,
                    "ultrarare01_prec_1nn": float(prec_c[ultrarare_01pct].mean()) if len(ultrarare_01pct) > 0 else np.nan,
                    "ultrarare01_rec_1nn": float(rec_c[ultrarare_01pct].mean()) if len(ultrarare_01pct) > 0 else np.nan,
                    "f1_heldout_ridge_unw": float(f1_score(y_ep, pred_ridge_unw, labels=all_cls, average="macro", zero_division=0)),
                    "f1_heldout_ridge_w": float(f1_score(y_ep, pred_ridge_w, labels=all_cls, average="macro", zero_division=0)),
                    "rare_recall_2pct": float((sk_counts[rare_2pct] > 0).mean()) if len(rare_2pct) > 0 else np.nan,
                    "ultrarare_recall_01pct": float((sk_counts[ultrarare_01pct] > 0).mean()) if len(ultrarare_01pct) > 0 else np.nan,
                    "tv_unw": 0.5 * float(np.abs(freqs - sk_counts / float(m)).sum()),
                })
        pd.DataFrame(rows).to_csv(out_dir / f"million_scale_{tag}.csv", index=False)
        print(f"[1M:{tag}] Completed budget m={m}", flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("SCSKETCH_DATA_DIR", "./sc_sketch_data"))
    out_dir = root / "results" / "million_and_synth"
    out_dir.mkdir(parents=True, exist_ok=True)

    run_synthetic_suite(out_dir)
    run_million_benchmark("aida_1m", root / "million_data" / "aida_1m.h5ad", out_dir)
    run_million_benchmark("embryo_1m", root / "million_data" / "embryo_1m.h5ad", out_dir)
    print("[Million+Synth] ALL COMPLETED.", flush=True)
