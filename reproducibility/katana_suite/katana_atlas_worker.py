#!/usr/bin/env python3
"""Per-atlas comprehensive multi-task, generalization, and certificate worker for UNSW Katana.

Executes for a single source atlas (--atlas_idx 0..8):
  0. Canonical preprocessing (CP10K -> log1p -> 2000 Seurat HVGs -> scale(max=10) -> 50-D PCA)
  1. Expanded 13-method x 6-budget x 10-seed Multi-Task & Weighted-vs-Unweighted Benchmark
     (Native spectral/coreset errors, Unweighted & Weighted k-means ARI/AMI + Centroid-Allocation
      diagnostics, Leiden ARI, Held-out vs Transductive 1-NN/5-NN/Ridge Macro-F1 & Rare Precision/Recall,
      and Unweighted & Weighted Differential-Expression Rare/Common Top-25 Marker Recovery)
  2. Uniform-Leverage alpha-Shrinkage Law-x-Measure Path & 9-Atlas lambda-Sensitivity Sweep
  3. True Biological Generalization A: Leave-One-Donor-Out (LODO) with zero-leakage refit PCA
  4. True Biological Generalization B: Cross-Atlas External Query Transfer via Cell Ontology (CL:)
  5. Non-Vacuous Query-Projected Ville Betting-Martingale Certificate vs V3 Worst-Case Spectral Certificate
"""
from __future__ import annotations

import argparse
import gc
import json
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
from numba import njit
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    silhouette_score,
)
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from samplers_v5 import (
    ALL_LABEL_FREE_SAMPLERS,
    SketchResult,
    ridge_leverage_scores,
    sample_coreset,
    sample_rls,
)

ATLAS_LIST = [
    "bone_marrow",
    "spleen",
    "thymus",
    "intestine",
    "vasculature",
    "salivary",
    "retina",
    "heart_dev",
    "lung",
]

EXT_MAP = {
    "bone_marrow": [
        ("bm_smartseq2", "ext_bone_marrow_ss2.h5ad", None),
        ("bm_cns_immune_10x", "ext_bone_marrow_cns_immune.h5ad", "bone marrow"),
    ],
    "spleen": [("spleen_ext", "ext_spleen.h5ad", None)],
    "thymus": [("thymus_ext", "ext_thymus.h5ad", None)],
    "intestine": [("intestine_ext", "ext_intestine.h5ad", None)],
    "vasculature": [("vasculature_ext", "ext_vasculature.h5ad", None)],
    "salivary": [("salivary_ext", "ext_salivary.h5ad", None)],
    "retina": [("retina_ext", "ext_retina.h5ad", None)],
    "heart_dev": [("heart_tms_10x", "ext_heart_dev.h5ad", None)],
    "lung": [("lung_ext", "ext_lung.h5ad", None)],
}


# ---------------------------------------------------------------------------
# Fast Numba Ville Betting-Martingale Finite-Population Certificate
# ---------------------------------------------------------------------------
@njit
def certify_ville_martingale(h, mass, remainder, y, ranking, floors, norm, bets, log_threshold):
    """Anytime-valid finite-population betting supermartingale certificate (iid & successive PPSWOR)."""
    J, m = h.shape
    ok = np.ones(J, dtype=np.bool_)
    n_floors = floors.shape[1]
    n_bets = len(bets)
    adj_thresh = log_threshold + math.log(n_floors * n_bets)
    for j in range(J):
        a = ranking[j, 0]
        for k_idx in range(1, ranking.shape[1]):
            b = ranking[j, k_idx]
            total = -np.inf
            for l_idx in range(n_floors):
                D = norm[j, l_idx]
                if D <= 0.0:
                    continue
                log_prod = np.zeros(n_bets)
                old = 0.0
                fl = floors[j, l_idx]
                for t in range(m):
                    x = h[j, t]
                    yt = y[t]
                    sign = 1.0 if yt == a else (-1.0 if yt == b else 0.0)
                    ax = abs(x)
                    val = (ax if ax > fl else fl) + x * sign
                    U = (old + remainder[t] * val) / D - 1.0
                    old += mass[t] * val
                    for z in range(n_bets):
                        arg = 1.0 + bets[z] * U
                        if arg <= 1e-15:
                            log_prod[z] = -1e18
                        else:
                            log_prod[z] += math.log(arg)
                for z in range(n_bets):
                    lp = log_prod[z]
                    if total == -np.inf:
                        total = lp
                    else:
                        mx = total if total > lp else lp
                        mn = lp if total > lp else total
                        total = mx + math.log(1.0 + math.exp(mn - mx))
            if (not math.isfinite(total)) or (total < adj_thresh):
                ok[j] = False
                break
    return ok


# ---------------------------------------------------------------------------
# Preprocessing & Raw Count Extraction
# ---------------------------------------------------------------------------
def extract_raw_csr_and_obs(h5_path: Path):
    a = ad.read_h5ad(h5_path)
    if a.raw is not None:
        Xr = a.raw.X
        vnames = np.asarray(a.raw.var_names, dtype=str)
    else:
        Xr = a.X
        vnames = np.asarray(a.var_names, dtype=str)
    Xr = Xr.tocsr() if sp.issparse(Xr) else sp.csr_matrix(Xr)
    obs = a.obs.copy()
    del a
    gc.collect()
    return Xr, vnames, obs


def load_and_preprocess_atlas(ds_key: str, data_dir: Path, n_top_genes: int = 2000, npc: int = 50, min_type: int = 10):
    t0 = time.perf_counter()
    if ds_key == "intestine":
        Xr0, vn0, obs0 = extract_raw_csr_and_obs(data_dir / "intestine_c0.h5ad")
        Xr1, vn1, obs1 = extract_raw_csr_and_obs(data_dir / "intestine_c1.h5ad")
        if np.array_equal(vn0, vn1):
            Xr = sp.vstack([Xr0, Xr1], format="csr")
            vnames = vn0
        else:
            common, i0, i1 = np.intersect1d(vn0, vn1, return_indices=True)
            Xr = sp.vstack([Xr0[:, i0], Xr1[:, i1]], format="csr")
            vnames = common
        obs = pd.concat([obs0, obs1], axis=0, ignore_index=True)
        del Xr0, Xr1
    else:
        Xr, vnames, obs = extract_raw_csr_and_obs(data_dir / f"{ds_key}_c0.h5ad")

    labels = obs["cell_type"].astype(str).values
    cl_ids = obs["cell_type_ontology_term_id"].astype(str).values if "cell_type_ontology_term_id" in obs.columns else labels.copy()
    donors = obs["donor_id"].astype(str).values if "donor_id" in obs.columns else np.full(len(labels), "pool")

    vc = pd.Series(labels).value_counts()
    keep_types = vc[vc >= min_type].index
    mask = np.isin(labels, keep_types)
    Xr = Xr[mask].tocsr()
    labels = labels[mask]
    cl_ids = cl_ids[mask]
    donors = donors[mask]

    # Manual CP10K + log1p on sparse CSR
    cps = np.asarray(Xr.sum(axis=1)).ravel().astype(np.float64)
    cps[cps == 0] = 1.0
    Xn = Xr.multiply((1e4 / cps)[:, None]).tocsr()
    Xn.data = np.log1p(Xn.data.astype(np.float64))
    del Xr
    gc.collect()

    # HVG selection (Seurat flavor on CP10K+log1p)
    adata_tmp = sc.AnnData(
        X=Xn.astype(np.float32),
        obs=pd.DataFrame({"cell_type": labels}),
        var=pd.DataFrame(index=vnames),
    )
    sc.pp.highly_variable_genes(adata_tmp, n_top_genes=n_top_genes, flavor="seurat")
    hvg_mask = adata_tmp.var["highly_variable"].values
    hvg_idx = np.where(hvg_mask)[0]
    hvg_genes = vnames[hvg_idx]

    # Exact dense HVG matrix for scaling + PCA (n x 2000 float64 is only ~800 MB for n=50k)
    Xhvg = Xn[:, hvg_idx].toarray().astype(np.float64)
    del adata_tmp
    gc.collect()

    hvg_mean = Xhvg.mean(axis=0)
    hvg_std = Xhvg.std(axis=0, ddof=1)
    hvg_std[hvg_std == 0] = 1.0
    Xscaled = (Xhvg - hvg_mean) / hvg_std
    # Scanpy sc.pp.scale(..., zero_center=True, max_value=10) clips upper at +10 and lower at -10 in scanpy>=1.9
    np.clip(Xscaled, -10.0, 10.0, out=Xscaled)

    svd = TruncatedSVD(n_components=npc, algorithm="arpack", random_state=0)
    # Center Xscaled (already mean ~0 after clipping, recenter to match sc.tl.pca exactly)
    pca_shift = Xscaled.mean(axis=0)
    X_pca = svd.fit_transform(Xscaled - pca_shift).astype(np.float64)
    pca_components = svd.components_.astype(np.float64)  # (50, 2000)

    del Xscaled
    gc.collect()
    dt = time.perf_counter() - t0
    print(f"[{ds_key}] Preprocessed n={len(labels)}, K={len(np.unique(labels))}, donors={len(np.unique(donors))} in {dt:.1f}s", flush=True)
    return {
        "X_pca": X_pca,
        "Xn": Xn,           # sparse CSR (n x G) float64 for fast DE
        "Xhvg": Xhvg,       # dense (n x 2000) float64 for zero-leakage LODO refit
        "vnames": vnames,
        "labels": labels,
        "cl_ids": cl_ids,
        "donors": donors,
        "hvg_genes": hvg_genes,
        "hvg_mean": hvg_mean,
        "hvg_std": hvg_std,
        "pca_shift": pca_shift,
        "pca_components": pca_components,
    }


# ---------------------------------------------------------------------------
# Fast Evaluation Helpers (Spectral, Clustering, Leiden, Ridge, DE)
# ---------------------------------------------------------------------------
def eval_spectral_error(X_whitened: np.ndarray, G_white_target: np.ndarray, idx: np.ndarray, w: np.ndarray) -> float:
    """|| M^{-1/2} (G_hat - G) M^{-1/2} ||_op where M = G + lam I, G = (1/n) X^T X."""
    Xw_sub = X_whitened[idx]
    G_hat_white = (Xw_sub.T * w) @ Xw_sub
    diff = G_hat_white - G_white_target
    svals = np.linalg.eigvalsh(diff)
    return float(np.max(np.abs(svals)))


def eval_clustering_and_diagnostics(
    X: np.ndarray,
    y_int: np.ndarray,
    type_sizes: np.ndarray,
    top3_types: np.ndarray,
    top_lev_mask: np.ndarray,
    rare_cell_mask: np.ndarray,
    ref_full_centers: np.ndarray,
    ref_full_cost: float,
    idx: np.ndarray,
    w_hajek: np.ndarray,
    seed: int,
):
    n = len(X)
    K = len(type_sizes)
    Xs = X[idx]

    # Relative k-means cost error at full-data optimal centers
    d2_ref_sub = ((Xs[:, None, :] - ref_full_centers[None, :, :]) ** 2).sum(axis=2).min(axis=1)
    cost_unw_est = float(d2_ref_sub.mean())
    cost_w_est = float(np.dot(w_hajek, d2_ref_sub))
    km_rel_unw = abs(cost_unw_est - ref_full_cost) / max(ref_full_cost, 1e-12)
    km_rel_w = abs(cost_w_est - ref_full_cost) / max(ref_full_cost, 1e-12)

    # Precompute 1-NN index from all n cells to the m sketch cells once
    nn1 = KNeighborsClassifier(n_neighbors=1, algorithm="auto").fit(Xs, np.arange(len(idx)))
    near_sketch_pos = nn1.predict(X)

    out = {"km_cost_rel_unw": km_rel_unw, "km_cost_rel_w": km_rel_w}

    bulk_pairs = [(top3_types[0], top3_types[1]), (top3_types[0], top3_types[2]), (top3_types[1], top3_types[2])]
    bulk_denom = float(sum(type_sizes[a] * type_sizes[b] for a, b in bulk_pairs))

    # Random weight-permutation falsification control (breaks geometry-weight alignment while keeping exact weight marginal!)
    rng_perm = np.random.default_rng(seed + 77777)
    w_perm = rng_perm.permutation(w_hajek)

    for tag, sw in [("unw", None), ("w", w_hajek), ("wperm", w_perm)]:
        if len(np.unique(idx)) < K:
            km = KMeans(n_clusters=min(K, len(np.unique(idx))), n_init=3, random_state=seed).fit(Xs, sample_weight=sw)
        else:
            km = KMeans(n_clusters=K, n_init=5, random_state=seed).fit(Xs, sample_weight=sw)
        pred_1nn = km.labels_[near_sketch_pos]
        pred_ctr = km.predict(X)

        out[f"ari_{tag}_1nn"] = float(adjusted_rand_score(y_int, pred_1nn))
        out[f"ari_{tag}_ctr"] = float(adjusted_rand_score(y_int, pred_ctr))
        if tag == "wperm":
            continue
        out[f"ami_{tag}_1nn"] = float(adjusted_mutual_info_score(y_int, pred_1nn))

        # Centroid-allocation diagnostics on full population partition pred_ctr
        k_eff = km.cluster_centers_.shape[0]
        cnt = np.bincount(pred_ctr, minlength=k_eff)
        out[f"n_small_ctrs_{tag}"] = int(np.sum((cnt > 0) & (cnt < 0.01 * n)))
        out[f"n_high_lev_ctrs_{tag}"] = int(np.sum(2 * np.bincount(pred_ctr[top_lev_mask], minlength=k_eff) > cnt))

        # Confusion matrix a[true_k, pred_c]
        conf = np.bincount(k_eff * y_int + pred_1nn, minlength=K * k_eff).reshape(K, k_eff)
        co_bulk = sum(float(conf[a] @ conf[b]) for a, b in bulk_pairs) / max(bulk_denom, 1.0)
        out[f"co_bulk_{tag}"] = co_bulk

        # Dominant cluster purity of top-1 abundant class
        t0_id = top3_types[0]
        dom_c = int(np.argmax(conf[t0_id]))
        col_sum = conf[:, dom_c].sum()
        out[f"abundant_purity_{tag}"] = float(conf[t0_id, dom_c] / max(col_sum, 1))
        p_t0 = conf[t0_id] / max(conf[t0_id].sum(), 1)
        out[f"abundant_splits_{tag}"] = float(1.0 / max((p_t0 ** 2).sum(), 1e-12))

    return out, near_sketch_pos


def eval_leiden_ari(X: np.ndarray, y_int: np.ndarray, idx: np.ndarray, near_sketch_pos: np.ndarray, seed: int) -> float:
    """Graph-based Leiden clustering on the m-cell sketch + 1-NN propagation."""
    Xs = X[idx]
    m = len(Xs)
    k_nn = min(15, max(2, m - 1))
    ad_sk = sc.AnnData(X=Xs.astype(np.float32))
    sc.pp.neighbors(ad_sk, n_neighbors=k_nn, use_rep="X", random_state=seed)
    sc.tl.leiden(ad_sk, resolution=1.0, random_state=seed)
    sk_clusters = ad_sk.obs["leiden"].astype(int).values
    pred = sk_clusters[near_sketch_pos]
    return float(adjusted_rand_score(y_int, pred))


def fit_predict_ridge(X_train: np.ndarray, y_train_int: np.ndarray, K: int, X_test: np.ndarray, lam_ridge: float, sample_weight: np.ndarray | None = None):
    """Multi-class one-vs-rest regularized ridge classifier with intercept."""
    m, d = X_train.shape
    X_aug = np.column_stack([X_train, np.ones(m, dtype=np.float64)])
    Z_aug = np.column_stack([X_test, np.ones(len(X_test), dtype=np.float64)])
    if sample_weight is None:
        w = np.full(m, 1.0 / m, dtype=np.float64)
    else:
        w = np.asarray(sample_weight, dtype=np.float64)
        w = w / w.sum()
    Y_oh = np.eye(K, dtype=np.float64)[y_train_int]
    XtW = X_aug.T * w
    reg = np.diag(np.append(np.full(d, lam_ridge, dtype=np.float64), 1e-6 * lam_ridge))
    Theta = np.linalg.solve(XtW @ X_aug + reg, XtW @ Y_oh)
    scores = Z_aug @ Theta
    return np.argmax(scores, axis=1)


def eval_supervised_transfer(
    X: np.ndarray,
    y_int: np.ndarray,
    K: int,
    rare_type_ids: np.ndarray,
    common_type_ids: np.ndarray,
    idx: np.ndarray,
    near_sketch_pos: np.ndarray,
    w_hajek: np.ndarray,
    lam_ridge: float,
):
    n = len(X)
    all_classes = np.arange(K)
    # 1. Transductive 1-NN (V4 protocol)
    pred_trans = y_int[idx][near_sketch_pos]
    f1_trans = float(f1_score(y_int, pred_trans, labels=all_classes, average="macro", zero_division=0))

    # 2. Strict Held-Out Complement (X \ S)
    in_sketch = np.zeros(n, dtype=bool)
    in_sketch[idx] = True
    ho_mask = ~in_sketch
    X_ho = X[ho_mask]
    y_ho = y_int[ho_mask]

    pred_ho_1nn = pred_trans[ho_mask]
    prec_c, rec_c, f1_c, _ = precision_recall_fscore_support(y_ho, pred_ho_1nn, labels=all_classes, zero_division=0)
    f1_ho_1nn = float(f1_c.mean())
    bacc_ho_1nn = float(balanced_accuracy_score(y_ho, pred_ho_1nn))
    rare_f1 = float(f1_c[rare_type_ids].mean()) if len(rare_type_ids) > 0 else np.nan
    rare_prec = float(prec_c[rare_type_ids].mean()) if len(rare_type_ids) > 0 else np.nan
    rare_rec = float(rec_c[rare_type_ids].mean()) if len(rare_type_ids) > 0 else np.nan
    common_f1 = float(f1_c[common_type_ids].mean()) if len(common_type_ids) > 0 else np.nan

    # 3. 5-NN on Held-Out Complement (both unweighted/distance voting and importance-weighted voting!)
    k5 = min(5, len(idx))
    nn5 = NearestNeighbors(n_neighbors=k5).fit(X[idx])
    dists5, nbrs5 = nn5.kneighbors(X_ho)
    inv_d = 1.0 / (dists5 + 1e-8)
    nbr_labels = y_int[idx][nbrs5]  # (n_ho, k5)
    nbr_w = w_hajek[nbrs5]          # (n_ho, k5)
    votes_unw = np.zeros((len(X_ho), K), dtype=np.float64)
    votes_w = np.zeros((len(X_ho), K), dtype=np.float64)
    for col_j in range(k5):
        np.add.at(votes_unw, (np.arange(len(X_ho)), nbr_labels[:, col_j]), inv_d[:, col_j])
        np.add.at(votes_w, (np.arange(len(X_ho)), nbr_labels[:, col_j]), inv_d[:, col_j] * nbr_w[:, col_j])
    pred_ho_5nn = np.argmax(votes_unw, axis=1)
    pred_ho_5nn_w = np.argmax(votes_w, axis=1)
    f1_ho_5nn = float(f1_score(y_ho, pred_ho_5nn, labels=all_classes, average="macro", zero_division=0))
    f1_ho_5nn_w = float(f1_score(y_ho, pred_ho_5nn_w, labels=all_classes, average="macro", zero_division=0))

    # 4. Unweighted vs Importance-Weighted Ridge on Held-Out Complement
    pred_ridge_unw = fit_predict_ridge(X[idx], y_int[idx], K, X_ho, lam_ridge, sample_weight=None)
    pred_ridge_w = fit_predict_ridge(X[idx], y_int[idx], K, X_ho, lam_ridge, sample_weight=w_hajek)
    f1_ho_ridge_unw = float(f1_score(y_ho, pred_ridge_unw, labels=all_classes, average="macro", zero_division=0))
    f1_ho_ridge_w = float(f1_score(y_ho, pred_ridge_w, labels=all_classes, average="macro", zero_division=0))

    return {
        "f1_trans_1nn": f1_trans,
        "f1_heldout_1nn": f1_ho_1nn,
        "bacc_heldout_1nn": bacc_ho_1nn,
        "rare_f1_heldout_1nn": rare_f1,
        "rare_prec_heldout_1nn": rare_prec,
        "rare_rec_heldout_1nn": rare_rec,
        "common_f1_heldout_1nn": common_f1,
        "f1_heldout_5nn": f1_ho_5nn,
        "f1_heldout_5nn_w": f1_ho_5nn_w,
        "f1_heldout_ridge_unw": f1_ho_ridge_unw,
        "f1_heldout_ridge_w": f1_ho_ridge_w,
    }


def compute_de_markers_sparse(Xn_sub: sp.csr_matrix, y_sub: np.ndarray, K: int, top_k: int = 25, weights: np.ndarray | None = None):
    """Fast vectorized one-vs-rest Welch t-test on sparse CSR (supports unweighted and importance-weighted)."""
    m = Xn_sub.shape[0]
    Xn_sq = Xn_sub.multiply(Xn_sub)
    out = {}

    if weights is None:
        tot_sum = np.asarray(Xn_sub.sum(axis=0)).ravel()
        tot_sq = np.asarray(Xn_sq.sum(axis=0)).ravel()
        for c in range(K):
            mask = (y_sub == c)
            ng = int(mask.sum())
            nr = m - ng
            if ng < 2 or nr < 2:
                out[c] = None
                continue
            Xg = Xn_sub[mask]
            Xg_sq = Xn_sq[mask]
            sg = np.asarray(Xg.sum(axis=0)).ravel()
            sqg = np.asarray(Xg_sq.sum(axis=0)).ravel()
            mg = sg / ng
            vg = np.maximum(0.0, (sqg / ng - mg ** 2)) * (ng / (ng - 1.0))

            sr = tot_sum - sg
            sqr = tot_sq - sqg
            mr = sr / nr
            vr = np.maximum(0.0, (sqr / nr - mr ** 2)) * (nr / (nr - 1.0))

            tstat = (mg - mr) / (np.sqrt(vg / ng + vr / nr) + 1e-9)
            out[c] = set(np.argpartition(-tstat, top_k)[:top_k].tolist())
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()
        w2_tot = float((w ** 2).sum())
        tot_wm = np.asarray(w @ Xn_sub).ravel()
        tot_wsq = np.asarray(w @ Xn_sq).ravel()
        for c in range(K):
            mask = (y_sub == c)
            ng = int(mask.sum())
            nr = m - ng
            if ng < 2 or nr < 2:
                out[c] = None
                continue
            wg = w[mask]
            Wg = float(wg.sum())
            Wr = 1.0 - Wg
            if Wg <= 1e-12 or Wr <= 1e-12:
                out[c] = None
                continue
            wg_norm = wg / Wg
            mg = np.asarray(wg_norm @ Xn_sub[mask]).ravel()
            e2g = np.asarray(wg_norm @ Xn_sq[mask]).ravel()
            w2g = float((wg ** 2).sum())
            neff_g = max(1.05, (Wg ** 2) / max(w2g, 1e-18))
            vg = np.maximum(0.0, e2g - mg ** 2) * (neff_g / (neff_g - 1.0))

            mr = (tot_wm - Wg * mg) / Wr
            e2r = (tot_wsq - Wg * e2g) / Wr
            w2r = max(1e-18, w2_tot - w2g)
            neff_r = max(1.05, (Wr ** 2) / w2r)
            vr = np.maximum(0.0, e2r - mr ** 2) * (neff_r / (neff_r - 1.0))

            tstat = (mg - mr) / (np.sqrt(vg / neff_g + vr / neff_r) + 1e-9)
            out[c] = set(np.argpartition(-tstat, top_k)[:top_k].tolist())
    return out


def marker_overlap(gt_markers: dict, sk_markers: dict, class_ids: np.ndarray) -> float:
    vals = []
    for c in class_ids:
        c = int(c)
        if not gt_markers.get(c):
            continue
        sm = sk_markers.get(c)
        vals.append(len(gt_markers[c] & sm) / float(len(gt_markers[c])) if sm else 0.0)
    return float(np.mean(vals)) if vals else np.nan


def sample_scvalue_oracle(X: np.ndarray, labels_str: np.ndarray, m: int, seed: int = 0) -> SketchResult:
    """Official label-aware scValue baseline (evaluated strictly in its own oracle stratum)."""
    from scvalue import SCValue
    t0 = time.perf_counter()
    n = len(X)
    obs = pd.DataFrame({"cell_type": pd.Categorical(labels_str)}, index=[f"c_{i}" for i in range(n)])
    adata_in = sc.AnnData(X=np.zeros((n, 2), dtype=np.float32), obs=obs)
    adata_in.obsm["X_pca"] = X.astype(np.float64)
    scv = SCValue(
        adata=adata_in,
        sketch_size=m,
        use_rep="X_pca",
        cell_type_key="cell_type",
        n_trees=100,
        seed=seed,
        type_weighting="inv_cv",
        write_dv=False,
    )
    scv.value()
    ad_sub = scv.sketch(strategy="FB")
    idx = np.array([int(s.split("_")[1]) for s in ad_sub.obs_names], dtype=np.int64)
    if len(idx) > m:
        idx = idx[:m]
    elif len(idx) < m:
        rng = np.random.default_rng(seed)
        rem = np.setdiff1d(np.arange(n, dtype=np.int64), idx, assume_unique=True)
        idx = np.concatenate([idx, rng.choice(rem, size=m - len(idx), replace=False)])
    dt = time.perf_counter() - t0
    eq = np.full(m, 1.0 / m, dtype=np.float64)
    return SketchResult("scValue(label-oracle)", idx, eq, eq, eq, None, dt, {"stratum": "label_aware_oracle"})


# ---------------------------------------------------------------------------
# Main Per-Atlas Execution Pipeline
# ---------------------------------------------------------------------------
def run_atlas(ds_key: str, root_dir: Path):
    data_dir = root_dir / "data"
    ext_dir = root_dir / "ext_data"
    out_dir = root_dir / "results" / "per_atlas"
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_and_preprocess_atlas(ds_key, data_dir)
    X = bundle["X_pca"]
    Xn = bundle["Xn"]
    Xhvg = bundle["Xhvg"]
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

    # Precompute exact SVD, RLS, whitened matrix M^{-1/2} X for spectral error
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

    # Full-data reference metrics
    rng_probe = np.random.default_rng(0)
    probe_idx = rng_probe.choice(n, size=min(5000, n), replace=False)
    sil_5k = float(silhouette_score(X[probe_idx], y_int[probe_idx]))
    km_full = KMeans(n_clusters=K, n_init=5, random_state=0).fit(X)
    full_ari = float(adjusted_rand_score(y_int, km_full.labels_))
    full_ami = float(adjusted_mutual_info_score(y_int, km_full.labels_))
    ref_full_centers = km_full.cluster_centers_
    ref_full_cost = float(((X - ref_full_centers[km_full.labels_]) ** 2).sum(axis=1).mean())

    # Full-data ground-truth DE top-25 markers per class
    print(f"[{ds_key}] Computing full-data DE reference markers across {Xn.shape[1]} genes...", flush=True)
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
        "full_kmeans_ari": full_ari,
        "full_kmeans_ami": full_ami,
        "deff_median_ridge": deff,
        "max_leverage_mult": float(q_rls.max() * n),
        "top1pct_leverage_share": float(np.sort(q_rls)[::-1][: max(1, n // 100)].sum()),
        "top3_abundant_mass_share": float(freqs[top3_types].sum()),
    }
    with open(out_dir / f"{ds_key}_summary_meta.json", "w") as f:
        json.dump(summary_meta, f, indent=2)

    # =========================================================================
    # PART 1: Main 13-Method x 6-Budget x 10-Seed Multi-Task Benchmark
    # =========================================================================
    print(f"[{ds_key}] Starting Part 1: Main Multi-Task Benchmark...", flush=True)
    budgets = [m for m in (250, 500, 1000, 2000, 4000, 8000) if m < n - 50]
    seeds = range(10)
    sampler_suite = dict(ALL_LABEL_FREE_SAMPLERS)
    sampler_suite["Coreset-NoGuard"] = lambda X_in, m_in, seed=0, **kw: sample_coreset(X_in, m_in, seed=seed, full_fl=False, guard=False)

    rows_main = []
    t_p1 = time.perf_counter()
    for m in budgets:
        for mname, s_fn in sampler_suite.items():
            # scSampler-B1 exact O(nm) only up to m=2000 (scSampler-B16 covers all m up to 8000)
            if mname == "scSampler-B1" and m > 2000:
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
                leiden_ari = eval_leiden_ari(X, y_int, idx, near_pos, sd) if sd < 6 else np.nan

                sup_metrics = eval_supervised_transfer(
                    X, y_int, K, rare_2pct_ids, common_ids, idx, near_pos, w_haj, lam_gram
                )

                # DE marker recovery on budgets <= 4000 and seeds 0..5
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

                # Composition TV & Rare Recall & ESS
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

        # Separate label-aware oracle scValue at m in {250, 500, 1000, 2000} (seeds 0..5)
        if m <= 2000:
            for sd in range(6):
                try:
                    sk = sample_scvalue_oracle(X, labels_str, m, seed=sd)
                    idx = sk.indices
                    w_eq = sk.equal_weights
                    spec_unw = eval_spectral_error(X_whitened, G_white_target, idx, w_eq)
                    clus_metrics, near_pos = eval_clustering_and_diagnostics(
                        X, y_int, type_sizes, top3_types, top_lev_mask, rare_cell_mask,
                        ref_full_centers, ref_full_cost, idx, w_eq, sd
                    )
                    sup_metrics = eval_supervised_transfer(
                        X, y_int, K, rare_2pct_ids, common_ids, idx, near_pos, w_eq, lam_gram
                    )
                    sk_counts = np.bincount(y_int[idx], minlength=K)
                    row = {
                        "dataset": ds_key,
                        "stratum": "label_aware_oracle",
                        "method": "scValue",
                        "m": m,
                        "seed": sd,
                        "sample_sec": sk.elapsed_sec,
                        "spec_err_unw": spec_unw,
                        "spec_err_w": spec_unw,
                        "leiden_ari_unw": np.nan,
                        "de_rare_top25_unw": np.nan,
                        "de_common_top25_unw": np.nan,
                        "de_rare_top25_w": np.nan,
                        "de_common_top25_w": np.nan,
                        "rare_recall_2pct": float((sk_counts[rare_2pct_ids] > 0).mean()) if len(rare_2pct_ids) > 0 else np.nan,
                        "rare_recall_05pct": float((sk_counts[rare_05pct_ids] > 0).mean()) if len(rare_05pct_ids) > 0 else np.nan,
                        "tv_unw": 0.5 * float(np.abs(freqs - sk_counts / float(m)).sum()),
                        "tv_w": 0.5 * float(np.abs(freqs - sk_counts / float(m)).sum()),
                        "ess_ratio": 1.0,
                    }
                    row.update(clus_metrics)
                    row.update(sup_metrics)
                    rows_main.append(row)
                except Exception as exc:
                    print(f"[{ds_key}] scValue warning at m={m}, sd={sd}: {exc}", flush=True)

        print(f"[{ds_key}] Part 1 finished budget m={m} ({time.perf_counter() - t_p1:.1f}s)", flush=True)

    pd.DataFrame(rows_main).to_csv(out_dir / f"{ds_key}_main_multitask.csv", index=False)
    del Xn
    gc.collect()

    # =========================================================================
    # PART 2: Uniform-Leverage alpha-Shrinkage Path & 9-Atlas lambda Sweep
    # =========================================================================
    print(f"[{ds_key}] Starting Part 2: Law-Measure alpha-Shrinkage & lambda-Sensitivity...", flush=True)
    rows_al = []
    for alpha in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
        for law in ("successive", "pivotal", "iid"):
            if alpha == 1.0 and law == "iid":
                pass  # still safe since q_rls > 0 for all rows with non-zero norm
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
                        "f1_heldout_1nn": sup_m["f1_heldout_1nn"],
                        "f1_heldout_ridge_unw": sup_m["f1_heldout_ridge_unw"],
                        "f1_heldout_ridge_w": sup_m["f1_heldout_ridge_w"],
                        "rare_recall_2pct": float((sk_counts[rare_2pct_ids] > 0).mean()) if len(rare_2pct_ids) > 0 else np.nan,
                        "tv_unw": 0.5 * float(np.abs(freqs - sk_counts / float(m)).sum()),
                        "tv_w": 0.5 * float(np.abs(freqs - np.bincount(y_int[idx], weights=sk.hajek_weights, minlength=K)).sum()),
                    })

    # 9-Atlas lambda-sensitivity sweep
    U_c, s_c, _ = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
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
                    "f1_heldout_1nn": sup_m["f1_heldout_1nn"],
                    "f1_heldout_ridge_unw": sup_m["f1_heldout_ridge_unw"],
                    "f1_heldout_ridge_w": sup_m["f1_heldout_ridge_w"],
                    "rare_recall_2pct": float((sk_counts[rare_2pct_ids] > 0).mean()) if len(rare_2pct_ids) > 0 else np.nan,
                    "tv_unw": 0.5 * float(np.abs(freqs - sk_counts / float(m)).sum()),
                    "tv_w": np.nan,
                })
    pd.DataFrame(rows_al).to_csv(out_dir / f"{ds_key}_alpha_and_lambda.csv", index=False)

    # =========================================================================
    # PART 3: Leave-One-Donor-Out (LODO) True Biological Generalization
    # =========================================================================
    print(f"[{ds_key}] Starting Part 3: Leave-One-Donor-Out (LODO) Generalization...", flush=True)
    uniq_donors = sorted(np.unique(donors).tolist())
    lodo_methods = ["Uniform", "RP+FPS", "GeoSketch", "Hopper", "Treehopper", "scSampler-B16", "KernelHerding", "SeuratV5-Lev", "RLS", "Coreset", "Coreset-FL"]
    rows_lodo = []
    if len(uniq_donors) >= 2:
        for d_hold in uniq_donors:
            # Exclude locked development fold TSP21 on thymus (85 confirmatory LODO folds across 9 atlases)
            if ds_key == "thymus" and d_hold == "TSP21":
                continue
            te_mask = (donors == d_hold)
            tr_mask = ~te_mask
            if te_mask.sum() < 25 or tr_mask.sum() < 500:
                continue
            # Zero-leakage inductive PCA fit strictly on reference donors
            X_tr_raw = Xhvg[tr_mask]
            X_te_raw = Xhvg[te_mask]
            mu_tr = X_tr_raw.mean(axis=0)
            sd_tr = X_tr_raw.std(axis=0, ddof=1)
            sd_tr[sd_tr == 0] = 1.0
            X_tr_sc = np.clip((X_tr_raw - mu_tr) / sd_tr, -10.0, 10.0)
            X_te_sc = np.clip((X_te_raw - mu_tr) / sd_tr, -10.0, 10.0)
            sh_tr = X_tr_sc.mean(axis=0)
            svd_tr = TruncatedSVD(n_components=50, algorithm="randomized", random_state=0)
            X_tr_pca = svd_tr.fit_transform(X_tr_sc - sh_tr).astype(np.float64)
            X_te_pca = ((X_te_sc - sh_tr) @ svd_tr.components_.T).astype(np.float64)

            y_tr = y_int[tr_mask]
            y_te = y_int[te_mask]
            shared_classes = np.intersect1d(np.unique(y_tr), np.unique(y_te))
            if len(shared_classes) < 2:
                continue
            eval_te_mask = np.isin(y_te, shared_classes)
            X_te_eval = X_te_pca[eval_te_mask]
            y_te_eval = y_te[eval_te_mask]
            rare_shared = np.intersect1d(shared_classes, rare_2pct_ids)

            rls_tr, lam_tr, _ = ridge_leverage_scores(X_tr_pca)
            lam_gram_tr = lam_tr / float(len(X_tr_pca))

            # Full-reference donor ceiling
            full_1nn = KNeighborsClassifier(1).fit(X_tr_pca, y_tr).predict(X_te_eval)
            full_ridge = fit_predict_ridge(X_tr_pca, y_tr, K, X_te_eval, lam_gram_tr)
            f1_full_1nn = float(f1_score(y_te_eval, full_1nn, labels=shared_classes, average="macro", zero_division=0))
            f1_full_ridge = float(f1_score(y_te_eval, full_ridge, labels=shared_classes, average="macro", zero_division=0))

            for m in (250, 500, 1000, 2000):
                if m >= len(X_tr_pca) - 20:
                    continue
                for mname in lodo_methods:
                    for sd in range(5):
                        sk = ALL_LABEL_FREE_SAMPLERS[mname](X_tr_pca, m, seed=sd, precomputed_rls=rls_tr, lam=lam_tr)
                        idx = sk.indices
                        p1 = KNeighborsClassifier(1).fit(X_tr_pca[idx], y_tr[idx]).predict(X_te_eval)
                        p5 = KNeighborsClassifier(min(5, m), weights="distance").fit(X_tr_pca[idx], y_tr[idx]).predict(X_te_eval)
                        pr_unw = fit_predict_ridge(X_tr_pca[idx], y_tr[idx], K, X_te_eval, lam_gram_tr, sample_weight=None)
                        pr_w = fit_predict_ridge(X_tr_pca[idx], y_tr[idx], K, X_te_eval, lam_gram_tr, sample_weight=sk.hajek_weights)

                        _, _, f1_vec_1nn, _ = precision_recall_fscore_support(y_te_eval, p1, labels=shared_classes, zero_division=0)
                        rare_mask_sh = np.isin(shared_classes, rare_shared)
                        rows_lodo.append({
                            "dataset": ds_key,
                            "donor_fold": d_hold,
                            "n_train": int(len(X_tr_pca)),
                            "n_test_shared": int(len(y_te_eval)),
                            "n_shared_classes": int(len(shared_classes)),
                            "method": mname,
                            "m": m,
                            "seed": sd,
                            "f1_1nn": float(f1_vec_1nn.mean()),
                            "rare_f1_1nn": float(f1_vec_1nn[rare_mask_sh].mean()) if rare_mask_sh.any() else np.nan,
                            "f1_5nn": float(f1_score(y_te_eval, p5, labels=shared_classes, average="macro", zero_division=0)),
                            "f1_ridge_unw": float(f1_score(y_te_eval, pr_unw, labels=shared_classes, average="macro", zero_division=0)),
                            "f1_ridge_w": float(f1_score(y_te_eval, pr_w, labels=shared_classes, average="macro", zero_division=0)),
                            "full_ref_f1_1nn": f1_full_1nn,
                            "full_ref_f1_ridge": f1_full_ridge,
                        })
    pd.DataFrame(rows_lodo).to_csv(out_dir / f"{ds_key}_lodo_generalization.csv", index=False)
    del Xhvg
    gc.collect()

    # =========================================================================
    # PART 4: Cross-Atlas External Query Transfer (All 9/9 Tissues!)
    # =========================================================================
    print(f"[{ds_key}] Starting Part 4: Cross-Atlas External Query Transfer...", flush=True)
    rows_ext = []
    # Map source CL ontology IDs to integer vocabulary
    uniq_cl_src, y_src_cl = np.unique(cl_ids, return_inverse=True)
    K_cl = len(uniq_cl_src)
    cl_to_idx = {c: i for i, c in enumerate(uniq_cl_src)}
    src_cl_freqs = np.bincount(y_src_cl, minlength=K_cl) / float(n)
    rare_cl_ids = np.where(src_cl_freqs < 0.02)[0]

    for track_name, ext_fname, tissue_filter in EXT_MAP.get(ds_key, []):
        ext_path = ext_dir / ext_fname
        if not ext_path.exists():
            print(f"[{ds_key}] External file missing: {ext_path}", flush=True)
            continue
        try:
            Xr_e, vn_e, obs_e = extract_raw_csr_and_obs(ext_path)
            if track_name == "bm_smartseq2" and "donor_id" in obs_e.columns:
                # Exclude mice shared with Tabula Muris Senis 10x Bone Marrow (canonicalized age-sex-number)
                src_mice = set(np.unique(donors).tolist())
                def _canon_mouse(s: str) -> str:
                    parts = str(s).replace("_", "-").split("-")
                    if len(parts) == 3 and parts[1].isdigit() and parts[2] in ("M", "F"):
                        return f"{parts[0]}-{parts[2]}-{parts[1]}"
                    return str(s)
                canon_ext = np.array([_canon_mouse(x) for x in obs_e["donor_id"].astype(str).values])
                keep_disjoint = ~np.isin(canon_ext, list(src_mice))
                print(f"[{ds_key}] bm_smartseq2 donor-disjoint filter kept {keep_disjoint.sum()}/{len(keep_disjoint)} cells", flush=True)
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
                print(f"[{ds_key}] Track {track_name} has <2 shared CL classes, skipping.", flush=True)
                continue

            # Closed-label shared CL evaluation cells (recording coverage fraction transparently!)
            shared_mask_e = np.isin(ext_cl, shared_cl_strs)
            total_ext_cells = int(len(ext_cl))
            Xr_e = Xr_e[shared_mask_e].tocsr()
            ext_cl_eval = ext_cl[shared_mask_e]
            y_ext_cl = np.array([cl_to_idx[c] for c in ext_cl_eval], dtype=np.int64)
            shared_cl_int = np.array([cl_to_idx[c] for c in shared_cl_strs], dtype=np.int64)

            # Cap external query probe to 50,000 stratified cells if huge (>50k) for fast 1-NN
            if len(y_ext_cl) > 50000:
                rng_e = np.random.default_rng(42)
                sub_e = rng_e.choice(len(y_ext_cl), size=50000, replace=False)
                Xr_e = Xr_e[sub_e].tocsr()
                y_ext_cl = y_ext_cl[sub_e]

            # Project external counts onto frozen source CP10K -> log1p -> 2000 HVG mean/std -> 50-D PCA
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
            if len(present_src_cols) < 200:
                # Fallback: try gene symbols if var_names differed (e.g. symbol vs Ensembl)
                print(f"[{ds_key}] Track {track_name}: only {len(present_src_cols)} overlapping gene IDs.", flush=True)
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
                for mname in lodo_methods:
                    for sd in range(10):
                        sk = ALL_LABEL_FREE_SAMPLERS[mname](X, m, seed=sd, precomputed_rls=rls_scores, lam=lam_svd)
                        idx = sk.indices
                        p1 = KNeighborsClassifier(1).fit(X[idx], y_src_cl[idx]).predict(Z_ext)
                        p5 = KNeighborsClassifier(min(5, m), weights="distance").fit(X[idx], y_src_cl[idx]).predict(Z_ext)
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
                            "f1_5nn": float(f1_score(y_ext_cl, p5, labels=shared_cl_int, average="macro", zero_division=0)),
                            "f1_ridge_unw": float(f1_score(y_ext_cl, pr_unw, labels=shared_cl_int, average="macro", zero_division=0)),
                            "f1_ridge_w": float(f1_score(y_ext_cl, pr_w, labels=shared_cl_int, average="macro", zero_division=0)),
                            "full_ref_f1_1nn": f1_ext_full_1nn,
                            "full_ref_f1_ridge": f1_ext_full_ridge,
                        })
            print(f"[{ds_key}] External track {track_name} done (shared_CL={len(shared_cl_int)}, HVG_overlap={len(present_src_cols)})", flush=True)
        except Exception as exc:
            print(f"[{ds_key}] External track {track_name} failed: {exc}", flush=True)

    pd.DataFrame(rows_ext).to_csv(out_dir / f"{ds_key}_external_transfer.csv", index=False)

    # =========================================================================
    # PART 5: Non-Vacuous Prediction-Stability Certificate & Phase Transition m*
    # =========================================================================
    print(f"[{ds_key}] Starting Part 5: Non-Vacuous Prediction Certificates...", flush=True)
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

    # Full-reference ridge target Theta = A_c^{-1} H_c and margins gamma_j (for V3 worst-case audit)
    Y_pool_oh = np.eye(K_c, dtype=np.float64)[y_pool]
    H_c = (X_pool.T @ Y_pool_oh) / float(n_pool)
    Theta_c = np.linalg.solve(A_c, H_c)
    full_scores = Z_q @ Theta_c
    full_sorted = np.sort(full_scores, axis=1)
    gamma_q = full_sorted[:, -1] - full_sorted[:, -2]
    full_winner = np.argmax(full_scores, axis=1)

    # V3 Corollary 3.6 exact parameters
    eig_Ac, vec_Ac = np.linalg.eigh(A_c)
    Ac_inv_sqrt = (vec_Ac * (1.0 / np.sqrt(np.maximum(eig_Ac, 1e-15)))) @ vec_Ac.T
    Ac_sqrt = (vec_Ac * np.sqrt(np.maximum(eig_Ac, 1e-15))) @ vec_Ac.T
    Theta_AF = float(np.linalg.norm(Ac_sqrt @ Theta_c, ord="fro"))
    r_q = np.linalg.norm(Z_q @ Ac_inv_sqrt, axis=1)
    rho_alpha = float(np.max(lev_c / p_c))
    kappa_lam = float(np.max(np.linalg.eigvalsh(Ac_inv_sqrt @ G_c @ Ac_inv_sqrt)))
    rank_Gc = int(np.sum(eigs_c > 1e-12))
    # Exact V_H(p) and R_H(p)
    X_white_c = X_pool @ Ac_inv_sqrt  # (n_pool, d_aug)
    H_white_c = Ac_inv_sqrt @ H_c
    H_white_norm2 = float(np.sum(H_white_c ** 2))
    # || A^{-1/2} (x_i y_i^T / (n p_i) - H) ||_F^2 = ||x_white_i||^2 / (n p_i)^2 - 2 <x_white_i, H_white[:, y_i]> / (n p_i) + ||H_white||_F^2
    xw_norm2 = (X_white_c ** 2).sum(axis=1)
    ip_xh = np.einsum("ij,ij->i", X_white_c, H_white_c[:, y_pool].T)
    scale_np = float(n_pool) * p_c
    diff_frob2 = np.maximum(0.0, xw_norm2 / (scale_np ** 2) - 2.0 * ip_xh / scale_np + H_white_norm2)
    V_H = float(np.dot(p_c, diff_frob2))
    R_H = float(np.sqrt(np.max(diff_frob2)))

    # Precompute Ville Betting-Martingale query projections P_q = Z_q A_c^{-1}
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
    delta_tot = 0.05
    # Simultaneous family-wise threshold over all queries J_cert, (K_c-1) rivals, 2 laws, all seeds
    log_thresh = math.log(J_cert * max(K_c - 1, 1) * 2 * len(cert_seeds) / delta_tot)

    rows_cert = []
    max_b = max(cert_budgets)
    for law in ("iid_HH", "successive_PPSWOR"):
        for sd in cert_seeds:
            rng_c = np.random.default_rng(sd)
            if law == "iid_HH":
                draw = rng_c.choice(n_pool, size=max_b, replace=True, p=p_c).astype(np.int64)
                mass_vec = np.zeros(max_b, dtype=np.float64)
            else:
                keys = rng_c.exponential(scale=1.0, size=n_pool) / p_c
                part = np.argpartition(keys, max_b)[:max_b]
                draw = part[np.argsort(keys[part], kind="mergesort")].astype(np.int64)
                mass_vec = p_c[draw]
            rem_vec = 1.0 - np.r_[0.0, np.cumsum(mass_vec)[:-1]]
            rem_vec = np.maximum(rem_vec, 1e-15)
            h_mat = np.ascontiguousarray((P_q @ X_pool[draw].T) / (float(n_pool) * p_c[draw]))

            for m in cert_budgets:
                s_idx = draw[:m]
                if law == "iid_HH":
                    w_fit = 1.0 / (m * float(n_pool) * p_c[s_idx])
                else:
                    # Both raw unweighted ridge and Des Raj weighted ridge can be certified against full ridge!
                    w_fit = np.full(m, 1.0 / m, dtype=np.float64)

                # Candidate 1: Sketch-Gram Ridge (G_hat + lam I)^{-1} H_hat
                XtW = X_pool[s_idx].T * w_fit
                Theta_sk = np.linalg.solve(XtW @ X_pool[s_idx] + lam_c * np.eye(d_aug), XtW @ np.eye(K_c)[y_pool[s_idx]])
                rank_sk = np.argsort(-(Z_q @ Theta_sk), axis=1, kind="stable")
                pred_sk = rank_sk[:, 0]

                ok_ville = certify_ville_martingale(
                    h_mat[:, :m], mass_vec[:m], rem_vec[:m], y_pool[s_idx],
                    rank_sk, floors_q, norm_q, BETS, log_thresh
                )

                # Compare with V3 Corollary 3.6 Worst-Case Operator-Norm + Frobenius Certificate (delta_G = delta_H = 0.025)
                dG = 0.025
                dH = 0.025
                L_log = math.log(2.0 * max(rank_Gc, 1) / dG)
                # Solve m * eps^2 / (2 rho kappa + (2/3) rho eps) = L_log -> m eps^2 - (2/3) rho L_log eps - 2 rho kappa L_log = 0
                b_quad = (2.0 / 3.0) * rho_alpha * L_log / float(m)
                c_quad = 2.0 * rho_alpha * kappa_lam * L_log / float(m)
                eps_v3 = 0.5 * (b_quad + math.sqrt(b_quad ** 2 + 4.0 * c_quad))
                if eps_v3 < 1.0 and law == "iid_HH":
                    eta_markov = math.sqrt(V_H / (m * dH))
                    eta_mcd = math.sqrt(V_H / m) + R_H * math.sqrt(2.0 * math.log(1.0 / dH) / m)
                    eta_v3 = min(eta_markov, eta_mcd)
                    rad_v3 = (math.sqrt(2.0) * r_q / (1.0 - eps_v3)) * (eps_v3 * Theta_AF + eta_v3)
                    ok_v3 = gamma_q > rad_v3
                else:
                    ok_v3 = np.zeros(J_cert, dtype=bool)

                agree_sk = (pred_sk == full_winner)
                rows_cert.append({
                    "dataset": ds_key,
                    "law": law,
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

    pd.DataFrame(rows_cert).to_csv(out_dir / f"{ds_key}_certificates.csv", index=False)
    print(f"[{ds_key}] ALL 5 PARTS COMPLETED SUCCESSFULLY.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--atlas_idx", type=int, required=True, help="0..8 index into ATLAS_LIST")
    parser.add_argument("--root_dir", type=str, default=os.environ.get("SCSKETCH_DATA_DIR", "./sc_sketch_data"))
    args = parser.parse_args()
    ds = ATLAS_LIST[args.atlas_idx]
    run_atlas(ds, Path(args.root_dir))
