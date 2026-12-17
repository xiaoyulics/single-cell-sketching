#!/usr/bin/env python3
"""17-shard balanced zero-leakage LODO runner covering all 85 locked confirmatory biological folds!
- Shards 0..3: bone_marrow (17 folds -> 5, 4, 4, 4)
- Shards 4..9: heart_dev (36 folds -> 6, 6, 6, 6, 6, 6)
- Shards 10..16: spleen(6), thymus(4, excl TSP21), intestine(5), vasculature(5), salivary(4), retina(4), lung(4)
Uses randomized 7-power-iteration 50-D PCA (Codex 6.3 Astra §8 contract) and flushes CSVs after EVERY fold!
"""
from __future__ import annotations

import argparse
import gc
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

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.neighbors import KNeighborsClassifier

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from katana_atlas_worker import (
    certify_ville_martingale,
    compute_de_markers_sparse,
    extract_raw_csr_and_obs,
    fit_predict_ridge,
    marker_overlap,
)
from samplers_v5 import ALL_LABEL_FREE_SAMPLERS, ridge_leverage_scores


SHARD_SPECS = [
    ("bone_marrow", 0, 4),
    ("bone_marrow", 1, 4),
    ("bone_marrow", 2, 4),
    ("bone_marrow", 3, 4),
    ("heart_dev", 0, 6),
    ("heart_dev", 1, 6),
    ("heart_dev", 2, 6),
    ("heart_dev", 3, 6),
    ("heart_dev", 4, 6),
    ("heart_dev", 5, 6),
    ("spleen", 0, 1),
    ("thymus", 0, 1),
    ("intestine", 0, 1),
    ("vasculature", 0, 1),
    ("salivary", 0, 1),
    ("retina", 0, 1),
    ("lung", 0, 1),
]


def atomic_write_csv(df: pd.DataFrame, path: Path):
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def run_lodo_shard(shard_idx: int, root_dir: Path):
    ds_key, sub_idx, n_subs = SHARD_SPECS[shard_idx]
    data_dir = root_dir / "data"
    out_dir = root_dir / "results" / "strict_lodo"
    out_dir.mkdir(parents=True, exist_ok=True)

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

    labels_raw = obs["cell_type"].astype(str).values
    donors_raw = obs["donor_id"].astype(str).values
    cps = np.asarray(Xr.sum(axis=1)).ravel().astype(np.float64)
    cps[cps == 0] = 1.0
    Xn_all = Xr.multiply((1e4 / cps)[:, None]).tocsr()
    Xn_all.data = np.log1p(Xn_all.data.astype(np.float64))
    del Xr
    gc.collect()

    all_donors = [d for d in sorted(np.unique(donors_raw).tolist()) if not (ds_key == "thymus" and d == "TSP21")]
    my_donors = [d for i, d in enumerate(all_donors) if (i % n_subs) == sub_idx]
    print(f"[LODO-Shard {shard_idx:02d} | {ds_key} {sub_idx+1}/{n_subs}] Loaded in {time.perf_counter()-t0:.1f}s. Folds ({len(my_donors)}): {my_donors}", flush=True)

    methods = ["Uniform", "RP+FPS", "GeoSketch", "Hopper", "Treehopper", "scSampler-B16", "KernelHerding", "SeuratV5-Lev", "RLS", "Coreset", "Coreset-FL"]
    sh_csv = out_dir / f"shard_{shard_idx:02d}_{ds_key}_strict_lodo.csv"
    sh_cert = out_dir / f"shard_{shard_idx:02d}_{ds_key}_strict_lodo_cert.csv"
    done_folds = set()
    if sh_csv.exists() and sh_csv.stat().st_size > 500:
        df_pr = pd.read_csv(sh_csv)
        done_folds = set(df_pr["donor_fold"].astype(str).unique().tolist())
        rows_lodo = df_pr.to_dict(orient="records")
        rows_lodo_cert = pd.read_csv(sh_cert).to_dict(orient="records") if sh_cert.exists() else []
        print(f"[LODO-Shard {shard_idx:02d}] Resuming past folds {sorted(done_folds)}", flush=True)
    else:
        rows_lodo = []
        rows_lodo_cert = []
    BETS = np.array([0.1, 0.25, 0.5, 0.8], dtype=np.float64)
    FLOORS_MULT = np.array([0.0, 2.0, 4.0], dtype=np.float64)

    for d_hold in my_donors:
        if str(d_hold) in done_folds:
            continue
        tf = time.perf_counter()
        te_mask_raw = (donors_raw == d_hold)
        tr_mask_raw = ~te_mask_raw
        if te_mask_raw.sum() < 25 or tr_mask_raw.sum() < 500:
            continue

        tr_labels_all = labels_raw[tr_mask_raw]
        vc_tr = pd.Series(tr_labels_all).value_counts()
        keep_types = sorted(vc_tr[vc_tr >= 10].index.tolist())
        type_to_int = {t: i for i, t in enumerate(keep_types)}
        K_tr = len(keep_types)
        if K_tr < 2:
            continue

        tr_valid = tr_mask_raw & np.isin(labels_raw, keep_types)
        te_valid = te_mask_raw & np.isin(labels_raw, keep_types)
        if te_valid.sum() < 15:
            continue

        Xn_tr = Xn_all[tr_valid].tocsr()
        Xn_te = Xn_all[te_valid].tocsr()
        y_tr = np.array([type_to_int[t] for t in labels_raw[tr_valid]], dtype=np.int64)
        y_te = np.array([type_to_int[t] for t in labels_raw[te_valid]], dtype=np.int64)

        tr_freqs = np.bincount(y_tr, minlength=K_tr) / float(len(y_tr))
        rare_tr_ids = np.where(tr_freqs < 0.02)[0]
        comm_tr_ids = np.where(tr_freqs >= 0.02)[0]
        shared_cls = np.intersect1d(np.unique(y_tr), np.unique(y_te))
        if len(shared_cls) < 2:
            continue

        # Train-only Seurat 2,000-HVG selection (strict zero test-donor leakage!)
        ad_tr = sc.AnnData(X=Xn_tr.astype(np.float32), var=pd.DataFrame(index=vnames))
        sc.pp.highly_variable_genes(ad_tr, n_top_genes=2000, flavor="seurat")
        hvg_idx = np.where(ad_tr.var["highly_variable"].values)[0]
        del ad_tr

        Xh_tr = Xn_tr[:, hvg_idx].toarray().astype(np.float64)
        Xh_te = Xn_te[:, hvg_idx].toarray().astype(np.float64)
        mu_tr = Xh_tr.mean(axis=0)
        sd_tr = np.maximum(Xh_tr.std(axis=0, ddof=1), 1e-6)
        Xs_tr = np.clip((Xh_tr - mu_tr) / sd_tr, -10.0, 10.0)
        Xs_te = np.clip((Xh_te - mu_tr) / sd_tr, -10.0, 10.0)
        sh_tr = Xs_tr.mean(axis=0)
        # Codex §8 contract: 50-component randomized PCA with 7 power iterations and seed 0
        svd = TruncatedSVD(n_components=50, algorithm="randomized", n_iter=7, random_state=0)
        X_tr_pca = svd.fit_transform(Xs_tr - sh_tr).astype(np.float64)
        X_te_pca = ((Xs_te - sh_tr) @ svd.components_.T).astype(np.float64)
        del Xh_tr, Xh_te, Xs_tr, Xs_te

        rls_tr, lam_tr, _ = ridge_leverage_scores(X_tr_pca)
        lam_gram_tr = lam_tr / float(len(X_tr_pca))

        p1_full = KNeighborsClassifier(1).fit(X_tr_pca, y_tr).predict(X_te_pca)
        pr_full = fit_predict_ridge(X_tr_pca, y_tr, K_tr, X_te_pca, lam_gram_tr)
        f1_full_1nn = float(f1_score(y_te, p1_full, labels=shared_cls, average="macro", zero_division=0))
        f1_full_ridge = float(f1_score(y_te, pr_full, labels=shared_cls, average="macro", zero_division=0))

        # Held-out-donor DE reference (restricting to training assayed genes with >=10 training cells for speed & Codex §8 contract!)
        gene_nnz = np.asarray((Xn_tr > 0).sum(axis=0)).ravel()
        elig_genes = np.where(gene_nnz >= 10)[0]
        Xn_tr_de = Xn_tr[:, elig_genes].tocsr()
        Xn_te_de = Xn_te[:, elig_genes].tocsr()
        gt_de_tr = compute_de_markers_sparse(Xn_tr_de, y_tr, K_tr, top_k=25, weights=None)
        gt_de_te = compute_de_markers_sparse(Xn_te_de, y_te, K_tr, top_k=25, weights=None)
        usable_te_rare = np.array([c for c in rare_tr_ids if gt_de_te.get(int(c)) is not None], dtype=np.int64)
        usable_te_comm = np.array([c for c in comm_tr_ids if gt_de_te.get(int(c)) is not None], dtype=np.int64)

        for m in (250, 500, 1000, 2000):
            if m >= len(X_tr_pca) - 20:
                continue
            for mname in methods:
                if mname == "Hopper" and m > 250:
                    continue
                for sd in range(3):
                    sk = ALL_LABEL_FREE_SAMPLERS[mname](X_tr_pca, m, seed=sd, precomputed_rls=rls_tr, lam=lam_tr)
                    idx = sk.indices
                    p1 = KNeighborsClassifier(1).fit(X_tr_pca[idx], y_tr[idx]).predict(X_te_pca)
                    pr_unw = fit_predict_ridge(X_tr_pca[idx], y_tr[idx], K_tr, X_te_pca, lam_gram_tr, sample_weight=None)
                    pr_w = fit_predict_ridge(X_tr_pca[idx], y_tr[idx], K_tr, X_te_pca, lam_gram_tr, sample_weight=sk.hajek_weights)
                    _, _, f1_v, _ = precision_recall_fscore_support(y_te, p1, labels=shared_cls, zero_division=0)
                    rmask = np.isin(shared_cls, rare_tr_ids)

                    de_te_rare = de_te_comm = de_tr_rare = de_tr_comm = np.nan
                    if m == 1000 and sd < 3:
                        sk_de = compute_de_markers_sparse(Xn_tr_de[idx], y_tr[idx], K_tr, top_k=25, weights=None)
                        de_tr_rare = marker_overlap(gt_de_tr, sk_de, rare_tr_ids)
                        de_tr_comm = marker_overlap(gt_de_tr, sk_de, comm_tr_ids)
                        de_te_rare = marker_overlap(gt_de_te, sk_de, usable_te_rare) if len(usable_te_rare) > 0 else np.nan
                        de_te_comm = marker_overlap(gt_de_te, sk_de, usable_te_comm) if len(usable_te_comm) > 0 else np.nan

                    rows_lodo.append({
                        "dataset": ds_key,
                        "donor_fold": d_hold,
                        "n_train": int(len(X_tr_pca)),
                        "n_test": int(len(y_te)),
                        "n_shared_cls": int(len(shared_cls)),
                        "method": mname,
                        "m": m,
                        "seed": sd,
                        "f1_1nn": float(f1_v.mean()),
                        "rare_f1_1nn": float(f1_v[rmask].mean()) if rmask.any() else np.nan,
                        "f1_ridge_unw": float(f1_score(y_te, pr_unw, labels=shared_cls, average="macro", zero_division=0)),
                        "f1_ridge_w": float(f1_score(y_te, pr_w, labels=shared_cls, average="macro", zero_division=0)),
                        "full_ref_f1_1nn": f1_full_1nn,
                        "full_ref_f1_ridge": f1_full_ridge,
                        "de_train_rare_m1000": de_tr_rare,
                        "de_train_comm_m1000": de_tr_comm,
                        "de_heldout_donor_rare_m1000": de_te_rare,
                        "de_heldout_donor_comm_m1000": de_te_comm,
                    })

        # Clean Zero-Leakage Donor-Heldout Ville Betting-Martingale Certificate!
        J_q = min(512, len(X_te_pca))
        q_sel = np.random.default_rng(20261216).choice(len(X_te_pca), size=J_q, replace=False)
        Z_q = np.column_stack([X_te_pca[q_sel], np.ones(J_q)])
        X_p = np.column_stack([X_tr_pca, np.ones(len(X_tr_pca))])
        n_p, d_a = X_p.shape
        G_p = (X_p.T @ X_p) / float(n_p)
        eigs_p = np.linalg.eigvalsh(G_p)
        lam_p = float(np.median(eigs_p[eigs_p > 0]))
        A_p = G_p + lam_p * np.eye(d_a)
        lev_p = np.einsum("ij,ji->i", X_p, np.linalg.solve(A_p, X_p.T)) / float(n_p)
        p_prop = 0.1 / float(n_p) + 0.9 * (lev_p / lev_p.sum())
        p_prop /= p_prop.sum()

        P_q = np.linalg.solve(A_p, Z_q.T).T
        fl_q = np.zeros((J_q, len(FLOORS_MULT)))
        nm_q = np.zeros((J_q, len(FLOORS_MULT)))
        for st in range(0, J_q, 32):
            sl = slice(st, min(J_q, st + 32))
            hb = np.abs(P_q[sl] @ X_p.T) / (float(n_p) * p_prop)
            fl_q[sl] = (hb @ p_prop)[:, None] * FLOORS_MULT
            for li in range(len(FLOORS_MULT)):
                nm_q[sl, li] = np.maximum(hb, fl_q[sl, li, None]) @ p_prop

        full_win = np.argmax(P_q @ ((X_p.T @ np.eye(K_tr)[y_tr]) / float(n_p)), axis=1)
        c_budgets = [b for b in (250, 500, 1000, 2000, 4000) if b <= n_p - 50]
        if c_budgets:
            max_cb = max(c_budgets)
            log_thr = math.log(85.0 * J_q * max(K_tr - 1, 1) * 2.0 / 0.05)
            for law in ("iid_HH", "successive_PPSWOR"):
                rng_c = np.random.default_rng(31001)
                if law == "iid_HH":
                    drw = rng_c.choice(n_p, size=max_cb, replace=True, p=p_prop).astype(np.int64)
                    ms_v = np.zeros(max_cb)
                else:
                    ks = rng_c.exponential(size=n_p) / p_prop
                    pt = np.argpartition(ks, max_cb)[:max_cb]
                    drw = pt[np.argsort(ks[pt], kind="mergesort")].astype(np.int64)
                    ms_v = p_prop[drw]
                rm_v = np.maximum(1.0 - np.r_[0.0, np.cumsum(ms_v)[:-1]], 1e-15)
                hm = np.ascontiguousarray((P_q @ X_p[drw].T) / (float(n_p) * p_prop[drw]))
                for cb in c_budgets:
                    si = drw[:cb]
                    wf = (1.0 / (cb * float(n_p) * p_prop[si])) if law == "iid_HH" else np.full(cb, 1.0 / cb)
                    XtW = X_p[si].T * wf
                    Th = np.linalg.solve(XtW @ X_p[si] + lam_p * np.eye(d_a), XtW @ np.eye(K_tr)[y_tr[si]])
                    rk = np.argsort(-(Z_q @ Th), axis=1, kind="stable")
                    ok = certify_ville_martingale(hm[:, :cb], ms_v[:cb], rm_v[:cb], y_tr[si], rk, fl_q, nm_q, BETS, log_thr)
                    ag = (rk[:, 0] == full_win)
                    rq = np.isin(y_te[q_sel], rare_tr_ids)
                    rows_lodo_cert.append({
                        "dataset": ds_key,
                        "donor_fold": d_hold,
                        "law": law,
                        "m": cb,
                        "n_queries": int(J_q),
                        "n_rare_queries": int(rq.sum()),
                        "agree_count": int(ag.sum()),
                        "ville_cert_count": int(ok.sum()),
                        "ville_rare_cert_count": int((ok & rq).sum()),
                        "false_cert_count": int((ok & (~ag)).sum()),
                    })

        atomic_write_csv(pd.DataFrame(rows_lodo), out_dir / f"shard_{shard_idx:02d}_{ds_key}_strict_lodo.csv")
        atomic_write_csv(pd.DataFrame(rows_lodo_cert), out_dir / f"shard_{shard_idx:02d}_{ds_key}_strict_lodo_cert.csv")
        print(f"[LODO-Shard {shard_idx:02d} | {ds_key}] Fold {d_hold} saved in {time.perf_counter()-tf:.1f}s!", flush=True)

    print(f"[LODO-Shard {shard_idx:02d} | {ds_key}] ALL FOLDS IN SHARD COMPLETED!", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--shard_idx", type=int, required=True)
    p.add_argument("--root_dir", type=str, default=os.environ.get("SCSKETCH_DATA_DIR", "./sc_sketch_data"))
    args = p.parse_args()
    run_lodo_shard(args.shard_idx, Path(args.root_dir))
