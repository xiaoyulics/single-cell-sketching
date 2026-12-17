#!/usr/bin/env python3
"""High-budget million-cell runner (m in {5000, 10000, 20000}) for aida_1m & embryo_1m.
Runs the 7 sub-minute linear/partitioned methods first across all three budgets, then GeoSketch,
writing atomic checkpoints to million_scale_{tag}_hi.csv so full m=500..20000 curves complete in ~12 min.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("NUMBA_NUM_THREADS", "8")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, f1_score, precision_recall_fscore_support
from sklearn.neighbors import KNeighborsClassifier

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "code"))
from katana_million_and_synth import fit_predict_ridge_fast, preprocess_million_atlas_chunked
from samplers_v5 import ALL_LABEL_FREE_SAMPLERS, ridge_leverage_scores, sample_scsampler


def atomic_write_csv(df: pd.DataFrame, path: Path):
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def run_1m_hi(tag: str, root_dir: Path):
    h5_path = root_dir / "million_data" / f"{tag}.h5ad"
    out_dir = root_dir / "results" / "million_and_synth"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"million_scale_{tag}_hi.csv"

    t0 = time.perf_counter()
    X, labels_str, donors = preprocess_million_atlas_chunked(h5_path)
    n, d = X.shape
    uniq_types, y_int, type_sizes = np.unique(labels_str, return_inverse=True, return_counts=True)
    K = len(uniq_types)
    freqs = type_sizes / float(n)
    rare_2pct = np.where(freqs < 0.02)[0]
    ultrarare_01pct = np.where(freqs < 0.001)[0]

    t_svd0 = time.perf_counter()
    rls_scores, lam_svd, deff = ridge_leverage_scores(X)
    svd_sec = time.perf_counter() - t_svd0
    print(f"[1M-HI:{tag}] n={n}, K={K}, rare(<2%)={len(rare_2pct)}, ultra-rare(<0.1%)={len(ultrarare_01pct)}, exact SVD={svd_sec:.3f}s", flush=True)

    G = (X.T @ X) / float(n)
    lam_gram = lam_svd / float(n)
    M_gram = G + lam_gram * np.eye(d)
    ew, ev = np.linalg.eigh(M_gram)
    M_inv_sqrt = (ev * (1.0 / np.sqrt(np.maximum(ew, 1e-15)))) @ ev.T
    G_white_target = M_inv_sqrt @ G @ M_inv_sqrt

    rng_eval = np.random.default_rng(2026)
    rare_mask_all = np.isin(y_int, rare_2pct)
    rare_indices = np.where(rare_mask_all)[0]
    comm_indices = np.where(~rare_mask_all)[0]
    eval_comm = rng_eval.choice(comm_indices, size=min(80000, len(comm_indices)), replace=False)
    eval_probe_base = np.concatenate([rare_indices, eval_comm])

    n_splits_1m = max(16, n // 4000)
    fast_samplers = {
        "Uniform": ALL_LABEL_FREE_SAMPLERS["Uniform"],
        "RLS": ALL_LABEL_FREE_SAMPLERS["RLS"],
        "SeuratV5-Lev": ALL_LABEL_FREE_SAMPLERS["SeuratV5-Lev"],
        "Coreset": ALL_LABEL_FREE_SAMPLERS["Coreset"],
        "Coreset-FL": ALL_LABEL_FREE_SAMPLERS["Coreset-FL"],
        "Treehopper": ALL_LABEL_FREE_SAMPLERS["Treehopper"],
        "scSampler-B16": lambda X_in, m_in, seed=0: sample_scsampler(X_in, m_in, seed=seed, random_split=n_splits_1m),
    }

    rows = []
    if out_csv.exists():
        rows = pd.read_csv(out_csv).to_dict(orient="records")
    done_pairs = {(int(r["m"]), str(r["method"])) for r in rows}
    base_csv = out_dir / f"million_scale_{tag}.csv"
    if base_csv.exists():
        bdf = pd.read_csv(base_csv)
        for (bm, bmeth), grp in bdf.groupby(["m", "method"]):
            if len(grp) >= 3:
                done_pairs.add((int(bm), str(bmeth)))

    def eval_method_budget(m: int, mname: str, s_fn, seeds):
        if (m, mname) in done_pairs:
            return
        tm0 = time.perf_counter()
        for sd in seeds:
            sk = s_fn(X, m, seed=sd)
            idx = sk.indices
            w_eq = sk.equal_weights
            w_unb = sk.unbiased_weights
            w_haj = sk.hajek_weights

            Xw_sub = X[idx] @ M_inv_sqrt
            spec_unw = float(np.max(np.abs(np.linalg.eigvalsh((Xw_sub.T * w_eq) @ Xw_sub - G_white_target))))
            spec_w = float(np.max(np.abs(np.linalg.eigvalsh((Xw_sub.T * w_unb) @ Xw_sub - G_white_target))))

            in_sk = np.zeros(n, dtype=bool)
            in_sk[idx] = True
            ep = eval_probe_base[~in_sk[eval_probe_base]]
            X_ep = X[ep]
            y_ep = y_int[ep]

            nn1 = KNeighborsClassifier(n_neighbors=1).fit(X[idx], np.arange(m))
            near_ep = nn1.predict(X_ep)

            km_unw = KMeans(n_clusters=K, n_init=3, random_state=sd).fit(X[idx])
            ari_unw = float(adjusted_rand_score(y_ep, km_unw.labels_[near_ep]))
            km_w = KMeans(n_clusters=K, n_init=3, random_state=sd).fit(X[idx], sample_weight=w_haj)
            ari_w = float(adjusted_rand_score(y_ep, km_w.predict(X_ep)))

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
        done_pairs.add((m, mname))
        atomic_write_csv(pd.DataFrame(rows), out_csv)
        print(f"[1M-HI:{tag}] Saved m={m} | {mname} in {time.perf_counter()-tm0:.1f}s (rows={len(rows)})", flush=True)

    # Pass 1: all 7 fast scalable methods across m = 5000, 10000, 20000 (5 seeds each)
    for m in [5000, 10000, 20000]:
        for mname, s_fn in fast_samplers.items():
            eval_method_budget(m, mname, s_fn, range(5))

    # Pass 2: GeoSketch across m = 5000, 10000, 20000 (3 seeds each so all 3 budgets finish well inside 30 min)
    for m in [5000, 10000, 20000]:
        eval_method_budget(m, "GeoSketch", ALL_LABEL_FREE_SAMPLERS["GeoSketch"], range(3))

    print(f"[1M-HI:{tag}] ALL COMPLETED in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", type=str, required=True, choices=["aida_1m", "embryo_1m"])
    p.add_argument("--root_dir", type=str, default=os.environ.get("SCSKETCH_DATA_DIR", "./sc_sketch_data"))
    args = p.parse_args()
    run_1m_hi(args.tag, Path(args.root_dir))
