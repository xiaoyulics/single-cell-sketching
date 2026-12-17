#!/usr/bin/env python3
"""Programmatic Statistical Reduction, Paired 10,000-Draw Shared-Donor Cluster Reweighting
(max-t simultaneous intervals), and Automated LaTeX Table Generator for the V5 Single-Cell
Sketching Monograph (incorporating Codex 6.3 Astra Round 2 Findings A6--A13 & B3).
"""
from __future__ import annotations

import glob
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES = ROOT / "katana_results"
MONO = ROOT / "monograph"
TAB_DIR = MONO / "tables"

ATLAS_ORDER = [
    "bone_marrow", "lung", "thymus", "spleen", "intestine",
    "vasculature", "salivary", "retina", "heart_dev",
]
ATLAS_PRETTY = {
    "bone_marrow": "Bone Marrow (Mouse)",
    "lung": "Lung (Human)",
    "thymus": "Thymus (Human)",
    "spleen": "Spleen (Human)",
    "intestine": "Intestine (Human)",
    "vasculature": "Vasculature (Human)",
    "salivary": "Salivary (Human)",
    "retina": "Retina (Human)",
    "heart_dev": r"Dev.\ Heart (Mouse)",
}
SHORT_ATLAS = {
    "bone_marrow": "BM",
    "lung": "Lung",
    "thymus": "Thymus",
    "spleen": "Spleen",
    "intestine": "Intest.",
    "vasculature": "Vascul.",
    "salivary": "Saliv.",
    "retina": "Retina",
    "heart_dev": "Heart",
}
METHOD_ORDER = [
    "Uniform", "RLS", "Coreset", "Coreset-FL", "SeuratV5-Lev",
    "GeoSketch", "RP+FPS", "Hopper", "Treehopper",
    "scSampler-B1", "scSampler-B16", "KernelHerding",
]
METHOD_TEX = {
    "Uniform": r"\unif{}",
    "RLS": r"\rls{}",
    "RLS-DesRaj": r"\rls{}\textsc{-DesRaj}",
    "Coreset": r"\coreset{}",
    "Coreset-DesRaj": r"\coreset{}\textsc{-DesRaj}",
    "Coreset-FL": r"\coresetfl{}",
    "Coreset-FL-DesRaj": r"\coresetfl{}\textsc{-DesRaj}",
    "Coreset-NoGuard": r"\coreset{}\textsc{-NoGuard}",
    "SeuratV5-Lev": r"\seuratlev{}",
    "GeoSketch": r"\geosk{}",
    "RP+FPS": r"\rpfps{}",
    "Hopper": r"\hopper{}",
    "Treehopper": r"\treehop{}",
    "scSampler-B1": r"\scsamp{}\textsc{-B1}",
    "scSampler-B16": r"\scsamp{}\textsc{-B16}",
    "KernelHerding": r"\kherd{}",
    "scValue": r"\scval{} (Oracle)",
}


def validated_shards(parts: list[pd.DataFrame], keys: list[str], ignore_cols: set[str] | None = None) -> pd.DataFrame:
    """Concatenate CSV shards while verifying zero scientific disagreement across any duplicate keys (Finding A8)."""
    if not parts:
        return pd.DataFrame()
    ignore = {"source_file", "sample_sec"} | (ignore_cols or set())
    rows = pd.concat(parts, ignore_index=True)
    score_cols = [
        c for c in rows.select_dtypes(include=[np.number]).columns
        if c not in keys and c not in ignore
    ]
    dup = rows.loc[rows.duplicated(keys, keep=False)]
    if not dup.empty and score_cols:
        for key, group in dup.groupby(keys, dropna=False):
            values = group[score_cols].to_numpy(dtype=float)
            if not np.allclose(values, values[:1], rtol=1e-10, atol=1e-10, equal_nan=True):
                raise ValueError(f"Conflicting duplicate shard rows for key={key} across {group['source_file'].tolist()}")
    return rows.sort_values("source_file").drop_duplicates(keys, keep="first").drop(columns=["source_file"], errors="ignore").reset_index(drop=True)


def sanitize_for_strict_json(obj):
    if isinstance(obj, dict):
        return {str(k): sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_strict_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    return obj


def load_all_results():
    # 1. Atlas summary metadata
    metas = []
    for ds in ATLAS_ORDER:
        p = RES / "per_atlas" / f"{ds}_summary_meta.json"
        if p.exists():
            with open(p) as f:
                metas.append(json.load(f))
    df_meta = pd.DataFrame(metas)

    # 2. Main multi-task + scValue oracle (validated across shards, zero silent overrides!)
    dfs_main = []
    for ds in ATLAS_ORDER:
        for p_str in sorted(glob.glob(str(RES / "per_atlas" / f"{ds}_main_multitask*.csv"))):
            p_obj = Path(p_str)
            if p_obj.stat().st_size > 10:
                dfs_main.append(pd.read_csv(p_obj).assign(source_file="0_" + p_obj.name if p_obj.name == f"{ds}_main_multitask.csv" else "1_" + p_obj.name))
        ps = RES / "per_atlas" / f"{ds}_scvalue_oracle.csv"
        if ps.exists() and ps.stat().st_size > 10:
            dfs_main.append(pd.read_csv(ps).assign(source_file="0_" + ps.name))
    df_main = validated_shards(dfs_main, ["dataset", "stratum", "method", "m", "seed"])

    # 3. Alpha & Lambda sweeps
    dfs_al = [pd.read_csv(p).assign(source_file=Path(p).name) for p in sorted(glob.glob(str(RES / "per_atlas" / "*_alpha_and_lambda.csv")))]
    df_al = validated_shards(dfs_al, ["dataset", "sweep_type", "law", "alpha", "lam_mult", "m", "seed"]) if dfs_al else pd.DataFrame()

    # 4. External cross-atlas transfer
    dfs_ext = [pd.read_csv(p).assign(source_file=Path(p).name) for p in sorted(glob.glob(str(RES / "per_atlas" / "*_external_transfer.csv"))) if Path(p).stat().st_size > 10]
    df_ext = validated_shards(dfs_ext, ["dataset", "external_track", "method", "m", "seed"]) if dfs_ext else pd.DataFrame()

    # 5. Certificates (in-atlas)
    dfs_cert = [pd.read_csv(p).assign(source_file=Path(p).name) for p in sorted(glob.glob(str(RES / "per_atlas" / "*_certificates.csv")))]
    df_cert = validated_shards(dfs_cert, ["dataset", "law", "m", "seed"]) if dfs_cert else pd.DataFrame()

    # 6. Held-out donor LODO (85 confirmatory folds)
    lodo_files = sorted(glob.glob(str(RES / "strict_lodo" / "shard_*_strict_lodo.csv")))
    if not lodo_files:
        lodo_files = sorted(glob.glob(str(RES / "strict_lodo" / "*_strict_lodo.csv")))
    df_lodo = validated_shards([pd.read_csv(p).assign(source_file=Path(p).name) for p in lodo_files], ["dataset", "donor_fold", "method", "m", "seed"]) if lodo_files else pd.DataFrame()

    lodo_cert_files = sorted(glob.glob(str(RES / "strict_lodo" / "shard_*_strict_lodo_cert.csv")))
    if not lodo_cert_files:
        lodo_cert_files = sorted(glob.glob(str(RES / "strict_lodo" / "*_strict_lodo_cert.csv")))
    df_lodo_cert = validated_shards([pd.read_csv(p).assign(source_file=Path(p).name) for p in lodo_cert_files], ["dataset", "donor_fold", "law", "m"]) if lodo_cert_files else pd.DataFrame()

    # 7. Million-cell & Synthetic (canonical base runs cover conflict-free m in {500,1000,2000}; _hi covers m >= 10000;
    #    conflicted m == 5000 shard overlap omitted pending runner reconciliation per Round 2/3 Finding A8)
    df_synth = pd.read_csv(RES / "million_and_synth" / "synthetic_mechanisms_v5.csv")
    parts_1m = []
    for tag in ("aida_1m", "embryo_1m"):
        p_base = RES / "million_and_synth" / f"million_scale_{tag}.csv"
        if p_base.exists():
            dfb = pd.read_csv(p_base)
            dfb = dfb[dfb["m"] <= 2000].assign(source_file=p_base.name)
            parts_1m.append(dfb)
        p_hi = RES / "million_and_synth" / f"million_scale_{tag}_hi.csv"
        if p_hi.exists():
            dfh = pd.read_csv(p_hi)
            dfh = dfh[dfh["m"] >= 10000].assign(source_file=p_hi.name)
            parts_1m.append(dfh)
    df_1m_raw = validated_shards(parts_1m, ["dataset", "method", "m", "seed"])
    # Keep 5-seed complete method-budget arms for primary two-cohort comparisons; archive 3-seed GeoSketch m=10000 separately
    if not df_1m_raw.empty:
        cnts = df_1m_raw.groupby(["dataset", "method", "m"])["seed"].transform("count")
        df_1m = df_1m_raw[cnts == 5].reset_index(drop=True)
    else:
        df_1m = pd.DataFrame()

    # 8. Paired BM centers & V4 replay audits
    df_bm_audit = pd.read_csv(ROOT / "audit_bm_centers.csv")
    df_v4_replay = pd.read_csv(ROOT / "audit_v4_replay.csv")
    df_reg = pd.read_csv(ROOT / "audit_lodo_registry.tsv", sep="\t")
    df_reg = df_reg[df_reg["confirmatory_included"] == True].copy()

    return {
        "meta": df_meta,
        "main": df_main,
        "al": df_al,
        "ext": df_ext,
        "cert": df_cert,
        "lodo": df_lodo,
        "lodo_cert": df_lodo_cert,
        "synth": df_synth,
        "1m": df_1m,
        "1m_all_raw": df_1m_raw,
        "bm_audit": df_bm_audit,
        "v4_replay": df_v4_replay,
        "reg": df_reg,
    }


def donor_cluster_bootstrap_max_t(df_lodo: pd.DataFrame, df_reg: pd.DataFrame, n_boot: int = 10000, seed: int = 20261216, nseeds: int | None = 3):
    """Exact paired within-(dataset, donor_fold, m, seed) LODO reweighting (Codex 6.3 Astra Finding A7).
    - Pairs each method with Uniform on identical (atlas, fold, budget, seeds 0..2), averaging seeds then budgets.
    - Equal weight to folds within strata, strata within atlases, and the 9 atlases (sum P = 1).
    - Hopper is paired strictly on m = 250 against Uniform on m = 250.
    - Draws 10,000 shared-cluster Exp(1) weights across the 65 unique donor/stage clusters.
    """
    if df_lodo.empty:
        return pd.DataFrame()

    lk = ["dataset", "donor_fold"]
    r = df_reg.rename(columns={"benchmark_key": "dataset", "query_unit_id": "donor_fold"}).sort_values(lk).reset_index(drop=True)
    ids = sorted(r["source_cluster_id"].unique().tolist())
    n_clusters = len(ids)

    rng = np.random.default_rng(seed)
    expo = rng.exponential(size=(n_boot, n_clusters))[:, pd.Index(ids).get_indexer(r["source_cluster_id"])]

    W = np.zeros_like(expo)
    P = np.zeros(len(r), dtype=np.float64)
    n_ds = r["dataset"].nunique()
    for ds, sub in r.groupby("dataset"):
        n_st = sub["stratum"].nunique()
        for _, ss in sub.groupby("stratum"):
            i = ss.index
            coeff = 1.0 / (n_ds * n_st)
            W[:, i] = coeff * expo[:, i] / expo[:, i].sum(axis=1, keepdims=True)
            P[i] = coeff / len(i)

    z = df_lodo if nseeds is None else df_lodo[df_lodo["seed"] < nseeds].copy()
    rowidx = pd.MultiIndex.from_frame(r[lk])
    methods = [m for m in ["RLS", "Coreset", "Coreset-FL", "SeuratV5-Lev", "GeoSketch", "RP+FPS", "Hopper", "Treehopper", "scSampler-B16", "KernelHerding"] if m in z["method"].unique()]

    specs = [
        ("f1_1nn_tight", [250, 500], "f1_1nn"),
        ("rare_f1_1nn", [250, 500, 1000, 2000], "rare_f1_1nn"),
        ("f1_1nn", [250, 500, 1000, 2000], "f1_1nn"),
        ("f1_ridge_w", [250, 500, 1000, 2000], "f1_ridge_w"),
    ]
    rows_out = []
    for met_tag, budgets, col_metric in specs:
        vals = []
        absolutes = []
        for name in methods:
            grid = [250] if name == "Hopper" else budgets
            sub = z[z["m"].isin(grid) & z["method"].isin(["Uniform", name])]
            p = sub.pivot(index=lk + ["m", "seed"], columns="method", values=col_metric)
            if nseeds is not None and len(p) != len(r) * len(grid) * nseeds:
                raise ValueError(f"Incomplete paired LODO support for {name} on {met_tag}: {len(p)} vs {len(r)*len(grid)*nseeds}")
            means = p.groupby(level=[0, 1, 2]).mean().groupby(level=[0, 1]).mean().reindex(rowidx)
            diff_vec = (means[name] - means["Uniform"]).to_numpy(dtype=np.float64)
            vals.append(diff_vec)
            absolutes.append((float(P @ means[name].to_numpy()), float(P @ means["Uniform"].to_numpy())))

        vec = np.array(vals).T  # (85, n_methods)
        pt = P @ vec
        rep = W @ vec
        sd = np.maximum(rep.std(axis=0, ddof=1), 1e-12)
        peak = np.max(np.abs(rep - pt[None, :]) / sd[None, :], axis=1)
        crit_95 = float(np.quantile(peak, 0.95))
        pw_bounds = np.quantile(rep, [0.025, 0.975], axis=0)

        for idx_m, name in enumerate(methods):
            sc_m, sc_u = absolutes[idx_m]
            rows_out.append({
                "method": name,
                "metric": met_tag,
                "n_clusters": n_clusters,
                "n_folds": int(len(r)),
                "win_folds": int((vec[:, idx_m] > 0).sum()),
                "method_score": sc_m,
                "matched_uniform_score": sc_u,
                "delta_vs_uniform": float(pt[idx_m]),
                "boot_se": float(sd[idx_m]),
                "pw_ci95_lo": float(pw_bounds[0, idx_m]),
                "pw_ci95_hi": float(pw_bounds[1, idx_m]),
                "max_t_crit95": crit_95,
                "simul_ci95_lo": float(pt[idx_m] - crit_95 * sd[idx_m]),
                "simul_ci95_hi": float(pt[idx_m] + crit_95 * sd[idx_m]),
            })
    return pd.DataFrame(rows_out)


def compute_hierarchical_lodo_de(df_lodo: pd.DataFrame, df_reg: pd.DataFrame) -> pd.DataFrame:
    lk = ["dataset", "donor_fold"]
    r = df_reg.rename(columns={"benchmark_key": "dataset", "query_unit_id": "donor_fold"}).sort_values(lk).reset_index(drop=True)
    P = np.zeros(len(r), dtype=np.float64)
    n_ds = r["dataset"].nunique()
    for ds, sub in r.groupby("dataset"):
        n_st = sub["stratum"].nunique()
        for _, ss in sub.groupby("stratum"):
            P[ss.index] = 1.0 / (n_ds * n_st * len(ss))
    rowidx = pd.MultiIndex.from_frame(r[lk])
    sub = df_lodo[(df_lodo["m"] == 1000) & (df_lodo["seed"] < 3)]
    out = {}
    for col in ("de_heldout_donor_rare_m1000", "de_heldout_donor_comm_m1000"):
        tb = sub.pivot_table(index=lk, columns="method", values=col).reindex(rowidx)
        vals = {}
        for mname in tb.columns:
            if mname == "Hopper" or tb[mname].isna().any():
                vals[mname] = np.nan
            else:
                vals[mname] = float(P @ tb[mname].to_numpy(dtype=np.float64))
        out[col] = vals
    return pd.DataFrame(out)


def write_latex_tables(data: dict, df_boot: pd.DataFrame) -> dict:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    df_meta = data["meta"]
    df_main = data["main"]
    df_al = data["al"]
    df_ext = data["ext"]
    df_cert = data["cert"]
    df_lodo = data["lodo"]
    df_lodo_cert = data["lodo_cert"]
    df_1m = data["1m"]

    # 1. Table: Nine Primary Atlases Overview
    if not df_meta.empty:
        lines = [
            r"\begin{table}[!htbp]",
            r"\caption{Summary of the nine primary single-cell reference atlases ($457{,}884$ total QC cells across $86$ donor/stage biological units; $85$ locked confirmatory LODO folds).}",
            r"\label{tab:atlases}",
            r"\centering\scriptsize",
            r"\renewcommand{\arraystretch}{1.10}\setlength{\tabcolsep}{4.2pt}",
            r"\resizebox{\textwidth}{!}{\begin{tabular}{lrrrrrrrrr}",
            r"\toprule",
            r"Atlas (Species) & Cells $n$ & Genes $G$ & Types $K$ & Rare ($<2\%$) & Very Rare ($<0.5\%$) & Units & $\deff(\lambda)$ & Peak Coh.\ $\chi$ & Full $K$-Means $\ARI$ \\",
            r"\midrule",
        ]
        meta_idx = df_meta.set_index("dataset")
        for ds in ATLAS_ORDER:
            if ds not in meta_idx.index:
                continue
            r = meta_idx.loc[ds]
            f_ari = r.get("full_kmeans_ari_mean6", r.get("full_kmeans_ari", np.nan))
            lines.append(
                f"{ATLAS_PRETTY[ds]} & {int(r['n_cells']):,} & {int(r['n_features_total']):,} & "
                f"{int(r['n_types'])} & {int(r['n_rare_2pct'])} & {int(r['n_rare_05pct'])} & "
                f"{int(r['n_donors'])} & {r['deff_median_ridge']:.1f} & {r['max_leverage_mult']:.1f}$\\times$ & {f_ari:.3f} \\\\"
            )
        lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
        (TAB_DIR / "tab_atlases.tex").write_text("\n".join(lines) + "\n")

    # 2. Table: Main Multi-Task 13-Method x 9-Atlas Benchmark (Findings A8 & A9)
    if not df_main.empty:
        limited = df_main["method"].isin(["Hopper", "scSampler-B1"])
        sub_2k = df_main.loc[
            df_main["m"].isin([250, 500, 1000, 2000])
            & (~limited | df_main["m"].isin([250, 500]))
        ].copy()
        per_ds = sub_2k.groupby(["dataset", "stratum", "method"], as_index=False).mean(numeric_only=True)
        agg_m = per_ds.groupby(["stratum", "method"], as_index=False).mean(numeric_only=True).set_index("method")

        sub_250 = df_main[df_main["m"] == 250].groupby(["dataset", "method"], as_index=False).mean(numeric_only=True)
        agg_250 = sub_250.groupby("method", as_index=False).mean(numeric_only=True).set_index("method")

        summary["main_9atlas_mean_m250_2000"] = agg_m.to_dict(orient="index")
        summary["main_9atlas_m250"] = agg_250.to_dict(orient="index")

        # Matched 6-seed comparison against scValue across all 9 tissues
        scv_ds = set(df_main[df_main["method"] == "scValue"]["dataset"].unique())
        for tag_scv, stop_m in [("matched_scvalue_6seed_m250_500", 500), ("matched_scvalue_6seed_m250_2000", 2000)]:
            z_scv = sub_2k[(sub_2k["m"] <= stop_m) & (sub_2k["seed"] < 6) & (sub_2k["dataset"].isin(scv_ds))]
            summary[tag_scv] = z_scv.groupby(["dataset", "method"], as_index=False).mean(numeric_only=True).groupby("method", as_index=False).mean(numeric_only=True).set_index("method")[["f1_heldout_1nn", "rare_f1_heldout_1nn", "ari_unw_1nn", "sample_sec"]].to_dict(orient="index")

        lines = [
            r"\begin{table}[!htbp]",
            r"\caption{Nine-atlas multi-task comparison across thirteen subsampling mechanisms (equal-weighted mean across nine atlases, $m \in \{250,500,1000,2000\}$, $10$ seeds for transfer and Lloyd $K$-means, $6$ seeds for DE; $^\dagger$unpartitioned \hopper{} and \scsamp{}\textsc{-B1} restricted to $m \in \{250,500\}$, see shared two-budget matrix in Table~\ref{tab:app-tight}). Both $\ARI_{\mathrm{raw}}$ and $\ARI_{\mathrm{DR}}$ use $1$-NN sketch-to-cohort propagation to hold the assignment rule fixed while changing equal weights to Ordered Des Raj $\Wdr$ on the identical drawn cells. \scval{} observes source labels $\mathbf{y}$ ($6$ seeds, $9$ atlases) and is quarantined in a separate oracle stratum; \rls{} times exclude cached once-per-atlas SVD.}",
            r"\label{tab:main-multitask}",
            r"\centering\scriptsize",
            r"\renewcommand{\arraystretch}{1.12}\setlength{\tabcolsep}{3.4pt}",
            r"\begin{tabular}{lrrrrrrrrrr}",
            r"\toprule",
            r"Method & $\mathrm{Spec}_{\mathrm{raw}}\downarrow$ & $\mathrm{Spec}_{\mathrm{DR}}\downarrow$ & $\ARI_{\mathrm{raw}}$ & $\ARI_{\mathrm{DR}}$ & $1$-NN $F_1$ & Rare $F_1$ & Rare Prec. & DE Rare & DE Comm. & Time (s) \\",
            r"\midrule",
        ]
        for mname in METHOD_ORDER:
            if mname not in agg_m.index:
                continue
            r = agg_m.loc[mname]
            has_dr = mname in ("RLS", "Coreset", "Coreset-FL", "SeuratV5-Lev")
            ari_dr_str = f"{r['ari_w_1nn']:.3f}" if has_dr else "---"
            spec_dr_str = f"{r['spec_err_w']:.3f}" if has_dr else "---"
            m_lbl = METHOD_TEX.get(mname, mname) + (r"$^\dagger$" if mname in ("Hopper", "scSampler-B1") else "")
            lines.append(
                f"{m_lbl} & {r['spec_err_unw']:.3f} & {spec_dr_str} & "
                f"{r['ari_unw_1nn']:.3f} & {ari_dr_str} & {r['f1_heldout_1nn']:.3f} & "
                f"{r['rare_f1_heldout_1nn']:.3f} & {r['rare_prec_heldout_1nn']:.3f} & "
                f"{r['de_rare_top25_unw']:.3f} & {r['de_common_top25_unw']:.3f} & {r['sample_sec']:.3f} \\\\"
            )
        if "scValue" in agg_m.index and len(scv_ds) == len(ATLAS_ORDER):
            r = agg_m.loc["scValue"]
            lines.append(r"\midrule")
            lines.append(
                f"{METHOD_TEX['scValue']} & {r['spec_err_unw']:.3f} & --- & "
                f"{r['ari_unw_1nn']:.3f} & --- & {r['f1_heldout_1nn']:.3f} & "
                f"{r['rare_f1_heldout_1nn']:.3f} & {r['rare_prec_heldout_1nn']:.3f} & "
                f"{r['de_rare_top25_unw']:.3f} & {r['de_common_top25_unw']:.3f} & {r['sample_sec']:.2f} \\\\"
            )
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (TAB_DIR / "tab_main_multitask.tex").write_text("\n".join(lines) + "\n")

        # 3. Table: Bone Marrow vs Lung Direct & Propagated Diagnostics (Finding A9)
        bm_lung = df_main[
            (df_main["dataset"].isin(["bone_marrow", "lung"])) &
            (df_main["method"].isin(["Uniform", "RLS", "Coreset-FL", "KernelHerding", "GeoSketch"])) &
            (df_main["m"].isin([250, 500, 1000, 2000, 4000]))
        ].groupby(["dataset", "method"], as_index=False).mean(numeric_only=True)
        summary["bm_lung_mechanisms"] = bm_lung.to_dict(orient="records")

        lines_bl = [
            r"\begin{table}[!htbp]",
            r"\caption{Direct-center and $1$-NN-propagated clustering diagnostics on Bone Marrow versus Lung across five budgets ($m \in \{250,\dots,4000\}$, $10$ seeds per budget, separate five-start Lloyd fits per arm). Ordered Des Raj ($\ARI_{\mathrm{DR,ctr}}$) reduces Bone Marrow propagated bulk coalescence ($\mathrm{Co}_{\mathrm{bulk}}$) and restores direct-center $\ARI$, whereas randomly permuted $\Wdr$ weights ($\ARI_{\mathrm{perm,ctr}}$) give lower direct $\ARI$ than $\Wdr$ in Bone Marrow and higher direct $\ARI$ in Lung.}",
            r"\label{tab:bm-lung-desraj}",
            r"\centering\scriptsize",
            r"\renewcommand{\arraystretch}{1.12}\setlength{\tabcolsep}{3.8pt}",
            r"\begin{tabular}{llrrrrrrr}",
            r"\toprule",
            r"Atlas & Selector & $\ARI_{\mathrm{raw,ctr}}$ & $\ARI_{\mathrm{DR,ctr}}$ & $\ARI_{\mathrm{perm,ctr}}$ & High-Lev.\ Ctrs & $\mathrm{Co}_{\mathrm{bulk,raw}}\downarrow$ & $\mathrm{Co}_{\mathrm{bulk,DR}}\downarrow$ & Top-1 Splits \\",
            r"\midrule",
        ]
        for ds in ("bone_marrow", "lung"):
            g = bm_lung[bm_lung["dataset"] == ds].set_index("method")
            for mname in ("Uniform", "RLS", "Coreset-FL", "KernelHerding", "GeoSketch"):
                if mname not in g.index:
                    continue
                r = g.loc[mname]
                has_w = mname in ("RLS", "Coreset-FL")
                dr_s = f"{r['ari_w_ctr']:.3f}" if has_w else "---"
                pm_s = f"{r['ari_wperm_ctr']:.3f}" if has_w else "---"
                cb_w = f"{r['co_bulk_w']:.3f}" if has_w else "---"
                lines_bl.append(
                    f"{ATLAS_PRETTY[ds]} & {METHOD_TEX[mname]} & {r['ari_unw_ctr']:.3f} & {dr_s} & {pm_s} & "
                    f"{r['n_high_lev_ctrs_unw']:.1f}" + (f" $\\to$ {r['n_high_lev_ctrs_w']:.1f}" if has_w else "") +
                    f" & {r['co_bulk_unw']:.3f} & {cb_w} & {r['abundant_splits_unw']:.2f} \\\\"
                )
            if ds == "bone_marrow":
                lines_bl.append(r"\midrule")
        lines_bl += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (TAB_DIR / "tab_bm_lung_desraj.tex").write_text("\n".join(lines_bl) + "\n")

        # Appendix Per-Atlas Clustering & 1-NN Tables (using masked sub_2k!)
        piv_ari = per_ds[per_ds["stratum"] == "label_free"].pivot(index="method", columns="dataset", values="ari_unw_1nn")
        piv_f1 = per_ds[per_ds["stratum"] == "label_free"].pivot(index="method", columns="dataset", values="f1_heldout_1nn")
        for tag_t, piv, cap_t, lbl_t in [
            ("tab_app_per_atlas_ari.tex", piv_ari, "Per-atlas unweighted $1$-NN-propagated clustering $\\ARI$ ($m \\in \\{250,500,1000,2000\\}$ mean across $10$ seeds; $^\\dagger$restricted to $m \\in \\{250,500\\}$).", "tab:app-ari"),
            ("tab_app_per_atlas_f1.tex", piv_f1, "Per-atlas non-sketch held-out $1$-NN $\\MacroF$ ($m \\in \\{250,500,1000,2000\\}$ mean across $10$ seeds; $^\\dagger$restricted to $m \\in \\{250,500\\}$).", "tab:app-f1"),
        ]:
            cols_ds = [d for d in ATLAS_ORDER if d in piv.columns]
            lt = [
                r"\begin{table}[!htbp]",
                f"\\caption{{{cap_t}}}",
                f"\\label{{{lbl_t}}}",
                r"\centering\scriptsize",
                r"\renewcommand{\arraystretch}{1.10}\setlength{\tabcolsep}{3.6pt}",
                r"\begin{tabular}{l" + "r" * (len(cols_ds) + 1) + "}",
                r"\toprule",
                "Method & " + " & ".join([SHORT_ATLAS.get(d, d) for d in cols_ds]) + r" & Mean \\",
                r"\midrule",
            ]
            for mname in METHOD_ORDER:
                if mname not in piv.index:
                    continue
                vals = [piv.loc[mname, d] for d in cols_ds]
                m_lbl = METHOD_TEX.get(mname, mname) + (r"$^\dagger$" if mname in ("Hopper", "scSampler-B1") else "")
                lt.append(m_lbl + " & " + " & ".join([f"{v:.3f}" for v in vals]) + f" & {np.nanmean(vals):.3f} \\\\")
            lt += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
            (TAB_DIR / tag_t).write_text("\n".join(lt) + "\n")

        # Strict shared tight-budget matrix m in {250, 500} (Findings A8 & A9)
        sub_tight = df_main[df_main["m"].isin([250, 500])].groupby(["dataset", "stratum", "method"], as_index=False).mean(numeric_only=True)
        agg_tight = sub_tight.groupby(["stratum", "method"], as_index=False).mean(numeric_only=True).set_index("method")
        summary["main_9atlas_shared_m250_500"] = agg_tight.to_dict(orient="index")
        lt_tight = [
            r"\begin{table}[!htbp]",
            r"\caption{Strict shared tight-budget nine-atlas comparison ($m \in \{250, 500\}$, identical two-budget grid across all $13$ mechanisms; Gram error uses $\Wdr$ where available and equal weights $1/m$ otherwise; $\ARI_{\mathrm{raw}}$ and $\ARI_{\mathrm{DR}}$ both use $1$-NN propagation; \scval{} uses $6$ seeds across all $9$ atlases).}",
            r"\label{tab:app-tight}",
            r"\centering\scriptsize",
            r"\renewcommand{\arraystretch}{1.11}\setlength{\tabcolsep}{3.6pt}",
            r"\resizebox{\textwidth}{!}{\begin{tabular}{lrrrrrrrrr}",
            r"\toprule",
            r"Method & Gram Err.$\downarrow$ & $\ARI_{\mathrm{raw}}$ & $\ARI_{\mathrm{DR}}$ & $1$-NN $F_1$ & Rare $F_1$ & RareCov ($1{-}M_c$) & DE Rare & DE Comm. & Time (s) \\",
            r"\midrule",
        ]
        for mname in METHOD_ORDER + (["scValue"] if ("scValue" in agg_tight.index and len(scv_ds) == len(ATLAS_ORDER)) else []):
            if mname not in agg_tight.index:
                continue
            if mname == "scValue":
                lt_tight.append(r"\midrule")
            r = agg_tight.loc[mname]
            has_dr = mname in ("RLS", "Coreset", "Coreset-FL", "SeuratV5-Lev")
            lt_tight.append(
                f"{METHOD_TEX.get(mname, mname)} & "
                + (f"{r['spec_err_w']:.3f}" if has_dr else f"{r['spec_err_unw']:.3f}")
                + f" & {r['ari_unw_1nn']:.3f} & " + (f"{r['ari_w_1nn']:.3f}" if has_dr else "---")
                + f" & {r['f1_heldout_1nn']:.3f} & {r['rare_f1_heldout_1nn']:.3f} & {100*r['rare_recall_2pct']:.1f}\\%"
                + f" & {r['de_rare_top25_unw']:.3f} & {r['de_common_top25_unw']:.3f} & {r['sample_sec']:.3f} \\\\"
            )
        lt_tight += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
        (TAB_DIR / "tab_app_tight_m250_500.tex").write_text("\n".join(lt_tight) + "\n")

    # 4. Table: 85-Fold Held-Out Donor Evaluation + Paired Cluster Reweighting (Findings A7 & B3)
    if not df_boot.empty and not df_lodo.empty:
        summary["lodo_bootstrap"] = df_boot.to_dict(orient="records")
        df_boot_allseeds = donor_cluster_bootstrap_max_t(df_lodo, data["reg"], nseeds=None)
        summary["lodo_bootstrap_allseeds_sensitivity"] = df_boot_allseeds.to_dict(orient="records")
        de_hier = compute_hierarchical_lodo_de(df_lodo, data["reg"])
        summary["lodo_hierarchical_de_m1000"] = de_hier.to_dict(orient="index")

        b_tight = df_boot[df_boot["metric"] == "f1_1nn_tight"].set_index("method")
        b_rare = df_boot[df_boot["metric"] == "rare_f1_1nn"].set_index("method")

        u_tight_ref = float(b_tight.loc["RLS", "matched_uniform_score"])
        u_hop_ref = float(b_tight.loc["Hopper", "matched_uniform_score"]) if "Hopper" in b_tight.index else np.nan
        u_rare_ref = float(b_rare.loc["RLS", "matched_uniform_score"])
        u_rare_hop = float(b_rare.loc["Hopper", "matched_uniform_score"]) if "Hopper" in b_rare.index else np.nan

        lines_l = [
            r"\begin{table}[!htbp]",
            f"\\caption{{Held-out donor/unit biological evaluation across $85$ confirmatory folds ($65$ unique donor/stage clusters; training-fitted $2{{,}}000$ HVGs, z-score scales, and $50$-D PCA; paired within atlas, fold, budget, and seeds $0$--$2$ with equal hierarchical weight across folds within strata, strata within atlases, and nine atlases). Overall $F_1$ and Wins use $m \\in \\{{250,500\\}}$ (matched \\unif{{}} $= {u_tight_ref:.3f}$); $\\Delta F_{{1,\\mathrm{{rare}}}}$ uses $m \\in \\{{250,500,1000,2000\\}}$ (matched \\unif{{}} $= {u_rare_ref:.3f}$). $^\\ddagger$\\hopper{{}} uses matched $m=250$ for both arms (matched \\unif{{}} overall $= {u_hop_ref:.3f}$, rare $= {u_rare_hop:.3f}$). Brackets show $10{{,}}000$-draw shared-cluster $\\mathrm{{Exp}}(1)$ max-$t$ $95\\%$ intervals across ten contrasts; DE reports held-out donor top-$25$ rare/common overlap at $m=1{{,}}000$.}}",
            r"\label{tab:lodo-bootstrap}",
            r"\centering\scriptsize",
            r"\renewcommand{\arraystretch}{1.13}\setlength{\tabcolsep}{3.8pt}",
            r"\begin{tabular}{lrrrrr}",
            r"\toprule",
            r"Method & Overall $F_1$ & $\Delta F_1$ [95\%] & $\Delta F_{1,\mathrm{rare}}$ [95\%] & Wins & DE (rare/common) \\",
            r"\midrule",
        ]
        if "Uniform" in de_hier.index:
            du = de_hier.loc["Uniform"]
            lines_l.append(
                f"\\unif{{}} (Ref.) & {u_tight_ref:.3f} & $+0.000$ (ref.) & $+0.000$ (ref.) & --- & "
                f"{du['de_heldout_donor_rare_m1000']:.3f} / {du['de_heldout_donor_comm_m1000']:.3f} \\\\"
            )
        for mname in ["RLS", "Coreset", "Coreset-FL", "SeuratV5-Lev", "GeoSketch", "RP+FPS", "Hopper", "Treehopper", "scSampler-B16", "KernelHerding"]:
            if mname not in b_tight.index:
                continue
            bt = b_tight.loc[mname]
            br = b_rare.loc[mname]
            m_lbl = METHOD_TEX[mname] + (r"$^\ddagger$" if mname == "Hopper" else "")
            if mname != "Hopper" and mname in de_hier.index and np.isfinite(de_hier.loc[mname, "de_heldout_donor_rare_m1000"]):
                dm = de_hier.loc[mname]
                de_s = f"{dm['de_heldout_donor_rare_m1000']:.3f} / {dm['de_heldout_donor_comm_m1000']:.3f}"
            else:
                de_s = "--- / ---"
            lines_l.append(
                f"{m_lbl} & {bt['method_score']:.3f} & "
                f"${bt['delta_vs_uniform']:+.3f}$ $[{bt['simul_ci95_lo']:+.3f}, {bt['simul_ci95_hi']:+.3f}]$ & "
                f"${br['delta_vs_uniform']:+.3f}$ $[{br['simul_ci95_lo']:+.3f}, {br['simul_ci95_hi']:+.3f}]$ & "
                f"{int(bt['win_folds'])}/{int(bt['n_folds'])} & "
                f"{de_s} \\\\"
            )
        lines_l += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (TAB_DIR / "tab_lodo_bootstrap.tex").write_text("\n".join(lines_l) + "\n")

    # 5. Table: External Cross-Atlas Transfer Across 10 Tracks from 9 Source Atlases (Finding A12)
    if not df_ext.empty:
        ext_tr = df_ext.groupby(["dataset", "external_track", "method"], as_index=False).mean(numeric_only=True)
        summary["external_tracks"] = ext_tr.to_dict(orient="records")
        ext_agg = ext_tr.groupby("method", as_index=False).mean(numeric_only=True).set_index("method")
        summary["external_agg"] = ext_agg.to_dict(orient="index")
        ext_tight = df_ext[df_ext["m"].isin([250, 500])].groupby(["dataset", "external_track", "method"], as_index=False).mean(numeric_only=True).groupby("method", as_index=False).mean(numeric_only=True).set_index("method")
        summary["external_agg_tight_m250_500"] = ext_tight.to_dict(orient="index")
        u_ext_t_all = float(ext_tight.loc["Uniform", "f1_1nn"]) if "Uniform" in ext_tight.index else np.nan
        u_ext_t_rare = float(ext_tight.loc["Uniform", "rare_f1_1nn"]) if "Uniform" in ext_tight.index else np.nan

        lines_e = [
            r"\begin{table}[!htbp]",
            f"\\caption{{Cross-atlas external query transfer across ten \\textsc{{CELLxGENE}} target tracks from nine source atlases mapped by exact Cell Ontology (\\texttt{{CL}}) identifiers ($m \\in \\{{250,\\dots,4000\\}}$, $5$ seeds per budget, tracks weighted equally; $^\\dagger$\\hopper{{}} evaluated on $m \\in \\{{250,500\\}}$, where matched \\unif{{}} scores ${u_ext_t_all:.3f}$ all-class and ${u_ext_t_rare:.3f}$ rare; recorded shared donor mouse IDs filtered where present in Smart-seq2 Bone Marrow).}}",
            r"\label{tab:external-crossatlas}",
            r"\centering\scriptsize",
            r"\renewcommand{\arraystretch}{1.12}\setlength{\tabcolsep}{4.0pt}",
            r"\begin{tabular}{lrrrrrr}",
            r"\toprule",
            r"Method & Ext.\ $1$-NN $F_1$ & Ext.\ Rare $F_1$ & Ext.\ $5$-NN $F_1$ & Wt.\ $5$-NN $F_1$ & Ridge Raw $F_1$ & Wt.\ Ridge $F_1$ \\",
            r"\midrule",
        ]
        for mname in ["Uniform", "RLS", "Coreset", "Coreset-FL", "SeuratV5-Lev", "GeoSketch", "RP+FPS", "Hopper", "Treehopper", "scSampler-B16", "KernelHerding"]:
            if mname not in ext_agg.index:
                continue
            r = ext_agg.loc[mname]
            f5w = r.get("f1_5nn_w", r["f1_5nn"])
            m_lbl = METHOD_TEX[mname] + (r"$^\dagger$" if mname == "Hopper" else "")
            lines_e.append(
                f"{m_lbl} & {r['f1_1nn']:.3f} & {r['rare_f1_1nn']:.3f} & "
                f"{r['f1_5nn']:.3f} & {f5w:.3f} & {r['f1_ridge_unw']:.3f} & {r['f1_ridge_w']:.3f} \\\\"
            )
        lines_e += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (TAB_DIR / "tab_external_crossatlas.tex").write_text("\n".join(lines_e) + "\n")

        # Appendix E: External Cross-Atlas Ontology & HVG Attrition Ledger
        att = df_ext.groupby(["dataset", "external_track"], as_index=False)[
            ["n_ext_total", "n_ext_evaluated", "n_shared_cl", "hvg_overlap", "full_ref_f1_1nn", "full_ref_f1_ridge"]
        ].first()
        summary["external_attrition_ledger"] = att.to_dict(orient="records")
        lt_att = [
            r"\begin{table}[!htbp]",
            r"\caption{Cross-atlas external validation cohort provenance, pre-cap Cell Ontology (\texttt{CL}) intersection, $50{,}000$-cell evaluation cap, and $2{,}000$-HVG overlap across all ten external query tracks (for Smart-seq2 Bone Marrow, $8{,}632$ cells after recorded animal-ID filtering precede restriction to the $11$ shared \texttt{CL} classes yielding $6{,}219$ evaluated cells).}",
            r"\label{tab:app-ext-attrition}",
            r"\centering\scriptsize",
            r"\renewcommand{\arraystretch}{1.11}\setlength{\tabcolsep}{4.0pt}",
            r"\resizebox{\textwidth}{!}{\begin{tabular}{llrrrrrr}",
            r"\toprule",
            r"Source Atlas & External Query Track & Pre-\texttt{CL} Cells & Eval.\ Shared-\texttt{CL} & Shared \texttt{CL}s & HVG Overlap & Full $1$-NN $F_1$ & Full Ridge $F_1$ \\",
            r"\midrule",
        ]
        for _, rw in att.iterrows():
            tr_clean = str(rw["external_track"]).replace("_", r"\_")
            lt_att.append(
                f"{ATLAS_PRETTY.get(rw['dataset'], rw['dataset'])} & \\texttt{{{tr_clean}}} & "
                f"{int(rw['n_ext_total']):,} & {int(rw['n_ext_evaluated']):,} & {int(rw['n_shared_cl'])} & "
                f"{int(rw['hvg_overlap'])}/2,000 & {rw['full_ref_f1_1nn']:.3f} & {rw['full_ref_f1_ridge']:.3f} \\\\"
            )
        lt_att += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
        (TAB_DIR / "tab_app_ext_attrition.tex").write_text("\n".join(lt_att) + "\n")

    # 6. Table: Million-Cell Scaling (AIDA 1.06M & Embryo 1.00M) (Findings A12 & B3)
    if not df_1m.empty:
        m_comm = df_1m[df_1m["m"].isin([500, 1000, 2000])].groupby(["dataset", "method"], as_index=False).mean(numeric_only=True)
        summary["million_scale_shared_500_2000"] = m_comm.to_dict(orient="records")
        m_hi = df_1m[df_1m["m"].isin([10000, 20000])].groupby(["dataset", "method", "m"], as_index=False).mean(numeric_only=True)
        summary["million_scale_high_budgets"] = m_hi.to_dict(orient="records")
        lines_m = [
            r"\begin{table}[!htbp]",
            r"\caption{Million-cell scaling on analyzed primary human cohorts: \textsc{AIDA} ($n=1{,}058{,}909$ PBMCs, $K=33$, $6$ types $<0.1\%$) and \textsc{Embryo} ($n=1{,}001{,}269$ cells, $K=71$, $28$ types $<0.1\%$), averaged over the shared 10-method grid $m \in \{500, 1000, 2000\}$ ($5$ seeds per budget; sampler-only wall-clock times excluding upstream preprocessing). Gram error uses $\Wdr$ for weighted proposals and equal weights otherwise; Raw (1-NN) reports unweighted $1$-NN-propagated $\ARI$, while Fit (direct) reports direct-center $\ARI$ for $\Wdr$-weighted fits and equal-weight \unif{}.}",
            r"\label{tab:million-scale}",
            r"\centering\scriptsize",
            r"\renewcommand{\arraystretch}{1.12}\setlength{\tabcolsep}{3.5pt}",
            r"\begin{tabular}{llrrrrrrrr}",
            r"\toprule",
            r"Cohort & Method & Time (s) & Gram err. & Raw (1-NN) & Fit (direct) & $F_1$ & Rare $F_1$ & Ultra $F_1$ & Ultra cov. \\",
            r"\midrule",
        ]
        for tag_1m, pretty_1m in [("aida_1m", "AIDA ($1.06\\text{M}$)"), ("embryo_1m", "Embryo ($1.00\\text{M}$)")]:
            g = m_comm[m_comm["dataset"] == tag_1m].set_index("method")
            if g.empty:
                continue
            for mname in ["Uniform", "RLS", "SeuratV5-Lev", "Coreset", "Coreset-FL", "GeoSketch", "Treehopper", "scSampler-B16", "RP+FPS", "KernelHerding"]:
                if mname not in g.index:
                    continue
                r = g.loc[mname]
                has_dr = mname in ("RLS", "Coreset", "Coreset-FL", "SeuratV5-Lev")
                show_fit = has_dr or (mname == "Uniform")
                lines_m.append(
                    f"{pretty_1m} & {METHOD_TEX[mname]} & {r['sample_sec']:.2f} & "
                    + (f"{r['spec_err_w']:.3f}" if has_dr else f"{r['spec_err_unw']:.3f}") +
                    f" & {r['ari_unw']:.3f} & " + (f"{r['ari_w']:.3f}" if show_fit else "---") +
                    f" & {r['f1_heldout_1nn']:.3f} & {r['rare2_f1_1nn']:.3f} & "
                    f"{r['ultrarare01_f1_1nn']:.3f} & {100*r['ultrarare_recall_01pct']:.1f}\\% \\\\"
                )
            if tag_1m == "aida_1m":
                lines_m.append(r"\midrule")
        lines_m += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (TAB_DIR / "tab_million_scale.tex").write_text("\n".join(lines_m) + "\n")

        m20k = df_1m[df_1m["m"] == 20000].groupby(["dataset", "method"], as_index=False).mean(numeric_only=True)
        if not m20k.empty:
            lt_20k = [
                r"\begin{table}[!htbp]",
                r"\caption{High-budget million-cell scaling at $m = 20{,}000$ ($1.89\%$ of \textsc{AIDA} and $2.00\%$ of \textsc{Embryo}, $5$ seeds per cohort across all seven scalable methods; column conventions match Table~\ref{tab:million-scale}).}",
                r"\label{tab:app-million-20k}",
                r"\centering\scriptsize",
                r"\renewcommand{\arraystretch}{1.11}\setlength{\tabcolsep}{3.6pt}",
                r"\resizebox{\textwidth}{!}{\begin{tabular}{llrrrrrrrr}",
                r"\toprule",
                r"Cohort & Method & Time (s) & Gram err. & Raw (1-NN) & Fit (direct) & $F_1$ & Rare $F_1$ & Ultra $F_1$ & Ultra cov. \\",
                r"\midrule",
            ]
            for tag_1m, pretty_1m in [("aida_1m", "AIDA ($1.06\\text{M}$)"), ("embryo_1m", "Embryo ($1.00\\text{M}$)")]:
                g = m20k[m20k["dataset"] == tag_1m].set_index("method")
                if g.empty:
                    continue
                for mname in ["Uniform", "RLS", "SeuratV5-Lev", "Coreset", "Coreset-FL", "Treehopper", "scSampler-B16"]:
                    if mname not in g.index:
                        continue
                    r = g.loc[mname]
                    has_dr = mname in ("RLS", "Coreset", "Coreset-FL", "SeuratV5-Lev")
                    show_fit = has_dr or (mname == "Uniform")
                    lt_20k.append(
                        f"{pretty_1m} & {METHOD_TEX[mname]} & {r['sample_sec']:.2f} & "
                        + (f"{r['spec_err_w']:.3f}" if has_dr else f"{r['spec_err_unw']:.3f}") +
                        f" & {r['ari_unw']:.3f} & " + (f"{r['ari_w']:.3f}" if show_fit else "---") +
                        f" & {r['f1_heldout_1nn']:.3f} & {r['rare2_f1_1nn']:.3f} & "
                        f"{r['ultrarare01_f1_1nn']:.3f} & {100*r['ultrarare_recall_01pct']:.1f}\\% \\\\"
                    )
                if tag_1m == "aida_1m":
                    lt_20k.append(r"\midrule")
            lt_20k += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
            (TAB_DIR / "tab_app_million_20k.tex").write_text("\n".join(lt_20k) + "\n")

    # 7. Table: Anytime-Valid Ville Prediction Certificates (Finding A6)
    if not df_cert.empty:
        cert_agg = df_cert.groupby(["law", "m"], as_index=False).agg({
            "n_queries": "sum",
            "emp_agree_count": "sum",
            "v3_cert_count": "sum",
            "ville_cert_count": "sum",
            "n_rare_queries": "sum",
            "ville_rare_cert_count": "sum",
            "ville_false_cert_count": "sum",
            "v3_spectral_eps": "mean",
        })
        cert_agg["emp_agree_pct"] = 100.0 * cert_agg["emp_agree_count"] / cert_agg["n_queries"]
        cert_agg["v3_cert_pct"] = 100.0 * cert_agg["v3_cert_count"] / cert_agg["n_queries"]
        cert_agg["ville_cert_pct"] = 100.0 * cert_agg["ville_cert_count"] / cert_agg["n_queries"]
        cert_agg["ville_rare_pct"] = 100.0 * cert_agg["ville_rare_cert_count"] / np.maximum(cert_agg["n_rare_queries"], 1)
        summary["certificates_9atlas"] = cert_agg.to_dict(orient="records")

        if not df_lodo_cert.empty:
            lc_agg = df_lodo_cert.groupby(["law", "m"], as_index=False).sum(numeric_only=True)
            lc_agg["ville_cert_pct"] = 100.0 * lc_agg["ville_cert_count"] / np.maximum(lc_agg["n_queries"], 1)
            lc_agg["agree_pct"] = 100.0 * lc_agg["agree_count"] / np.maximum(lc_agg["n_queries"], 1)
            summary["certificates_85fold_lodo"] = lc_agg.to_dict(orient="records")

        lines_c = [
            r"\begin{table}[!htbp]",
            r"\caption{Query-projected Ville supermartingale agreement certification (Theorem~\ref{thm:ville-cert}) versus the fixed-budget i.i.d.\ \textsc{HH} operator-norm perturbation radius ($\alpha=0.9$, augmented-intercept ridge). In-atlas arms evaluate $9{,}216$ query positions across $5$ seeds per budget ($46{,}080$ evaluations, per-atlas threshold $\log(1024(K-1)\cdot 3\cdot 5/0.05)$); the pooled $85$-fold LODO family evaluates $42{,}899$ held-out donor query positions per budget (fold threshold $\log(85 J_f(K_f-1)\cdot 2/0.05)$). Observed false certifications relative to the full-reference ridge winner equal \textbf{0} on every evaluated budget and arm.}",
            r"\label{tab:certificates}",
            r"\centering\scriptsize",
            r"\renewcommand{\arraystretch}{1.12}\setlength{\tabcolsep}{3.8pt}",
            r"\begin{tabular}{rrrrrrr}",
            r"\toprule",
            r"Budget $m$ & \textsc{HH} Tol.\ $\varepsilon_{\mathrm{spec}}$ & \textsc{HH} Op.-Norm (\%) & Ville i.i.d.\ \textsc{HH} (\%) & Ville Succ.\ \textsc{DR} (\%) & Ville $85$-Fold LODO (\%) & False Certs \\",
            r"\midrule",
        ]
        c_piv = cert_agg.pivot(index="m", columns="law")
        lc_piv = lc_agg.pivot(index="m", columns="law") if not df_lodo_cert.empty else None
        for m in sorted(cert_agg["m"].unique()):
            eps_s = c_piv.loc[m, ("v3_spectral_eps", "iid_HH")] if ("v3_spectral_eps", "iid_HH") in c_piv.columns else np.nan
            v3_p = c_piv.loc[m, ("v3_cert_pct", "iid_HH")] if ("v3_cert_pct", "iid_HH") in c_piv.columns else 0.0
            vh_p = c_piv.loc[m, ("ville_cert_pct", "iid_HH")] if ("ville_cert_pct", "iid_HH") in c_piv.columns else np.nan
            vd_col = "successive_DesRaj" if ("ville_cert_pct", "successive_DesRaj") in c_piv.columns else "successive_PPSWOR"
            vd_p = c_piv.loc[m, ("ville_cert_pct", vd_col)] if ("ville_cert_pct", vd_col) in c_piv.columns else np.nan
            lodo_s = "---"
            if lc_piv is not None and m in lc_piv.index and ("ville_cert_pct", "successive_PPSWOR") in lc_piv.columns:
                lodo_s = f"{lc_piv.loc[m, ('ville_cert_pct', 'successive_PPSWOR')]:.1f}\\%"
            tot_false = int(cert_agg[cert_agg["m"] == m]["ville_false_cert_count"].sum())
            if not df_lodo_cert.empty and m in df_lodo_cert["m"].values:
                tot_false += int(df_lodo_cert[df_lodo_cert["m"] == m]["false_cert_count"].sum())
            lines_c.append(
                f"{int(m):,} & {eps_s:.2f} & {v3_p:.1f}\\% & {vh_p:.1f}\\% & {vd_p:.1f}\\% & {lodo_s} & \\textbf{{{tot_false}}} \\\\"
            )
        lines_c += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (TAB_DIR / "tab_certificates.tex").write_text("\n".join(lines_c) + "\n")

    return summary


def main():
    data = load_all_results()
    df_boot = donor_cluster_bootstrap_max_t(data["lodo"], data["reg"], nseeds=3)
    summary = write_latex_tables(data, df_boot)
    clean_summary = sanitize_for_strict_json(summary)
    out_json = RES / "reduced_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(clean_summary, f, indent=2, allow_nan=False)
    print(f"Reduction complete! Wrote strict JSON {out_json} and LaTeX tables in {TAB_DIR}")


if __name__ == "__main__":
    main()
