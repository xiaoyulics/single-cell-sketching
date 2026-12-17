#!/usr/bin/env python3
"""Build Nature Portfolio flagship plates 3, 5, 6, 7, 8, and 9 at exact native 6.00-inch width:
  - Figure 3 (fig3_nature_multitask_benchmark.pdf): Nature Methods scIB-style 13x6 funkyheatmap + 3 budget scaling curves
  - Figure 5 (fig5_nature_hijacking_mechanisms.pdf): Theorem 4.4 phase switch, 9-atlas silhouette, 50D synthetic, permutation control
  - Figure 6 (fig6_nature_coverage_spillover.pdf): Tight-budget absence/covered deficit, precision trade-off, TV vs F1, runtime Pareto
  - Figure 7 (fig7_nature_de_markers.pdf): Rare/common Welch DE markers, Kish-n_eff reweighting, 85-fold donor Cleveland plot
  - Figure 8 (fig8_nature_generalization_million.pdf): 85-fold max-t forest, 10-track external dumbbell, 2.06M ultra-rare & runtime
  - Figure 9 (fig9_nature_ville_certificates.pdf): Law x Measure alpha sweeps & 46,080 + 42,899 Ville agreement audits
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import pearsonr

from nature_style import (
    NATURE_PAL, INK, AXIS_GRAY, MUTED_GRAY,
    apply_nature_rc, despine, panel_tag, set_log_budget_ticks,
    place_non_overlapping_labels, save_nature_fig,
)
from reduce_katana_results import (
    load_all_results,
    donor_cluster_bootstrap_max_t,
    compute_hierarchical_lodo_de,
)

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "monograph" / "figures"
PNG_DIR = ROOT / "visual_options" / "nature_suite"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PNG_DIR.mkdir(parents=True, exist_ok=True)

data = load_all_results()
df_meta = data["meta"]
df_main = data["main"]
df_al = data["al"]
df_ext = data["ext"]
df_cert = data["cert"]
df_lodo = data["lodo"]
df_lodo_cert = data["lodo_cert"]
df_1m = data["1m"]
df_synth = data["synth"]
df_boot = donor_cluster_bootstrap_max_t(df_lodo, data["reg"], nseeds=3)


# ============================================================================
# FIGURE 3: Nature Methods (scIB-style) 13x6 FunkyHeatmap + Budget Curves
# ============================================================================
def build_figure_3():
    apply_nature_rc()
    fig = plt.figure(figsize=(6.0, 5.85), dpi=300)

    panel_tag(fig, 0.012, 0.986, "a", "Nine-atlas multi-task scorecard (m in {250, 500, 1,000, 2,000}; †restricted to {250, 500}; ‡label-aware oracle, 6 seeds)")

    # Exact 13 rows matching Table 3 (12 label-free ordered by mechanism family + quarantined scValue oracle)
    methods_order = [
        ("RLS", "RLS", False, False),
        ("SeuratV5-Lev", "SeuratV5-Lev", False, False),
        ("Coreset", "Coreset", False, False),
        ("Coreset-FL", "Coreset-FL", False, False),
        ("Uniform", "Uniform", False, False),
        ("KernelHerding", "KernelHerding", False, False),
        ("Treehopper", "Treehopper", False, False),
        ("RP+FPS", "RP+FPS", False, False),
        ("scSampler-B16", "scSampler-B16", False, False),
        ("GeoSketch", "GeoSketch", False, False),
        ("scSampler-B1", "scSampler-B1†", True, False),
        ("Hopper", "Hopper†", True, False),
        ("scValue", "scValue‡ (Oracle)", False, True),
    ]

    cols_spec = [
        ("spec_err_unw", "Gram err. ($\\downarrow$)", False, "teal", "{:.2f}"),
        ("ari_unw_1nn", "ARI raw ($\\uparrow$)", True, "slate", "{:.3f}"),
        ("f1_heldout_1nn", "All 1-NN F1 ($\\uparrow$)", True, "blue", "{:.3f}"),
        ("rare_f1_heldout_1nn", "Rare F1 ($\\uparrow$)", True, "blue", "{:.3f}"),
        ("de_rare_top25_unw", "Rare DE ($\\uparrow$)", True, "green", "{:.3f}"),
        ("de_common_top25_unw", "Comm. DE ($\\uparrow$)", True, "green", "{:.3f}"),
    ]

    ramps = {
        "teal": LinearSegmentedColormap.from_list("r_teal", ["#EBF5F3", "#007A68"]),
        "slate": LinearSegmentedColormap.from_list("r_slate", ["#EDF1F6", "#375A7F"]),
        "blue": LinearSegmentedColormap.from_list("r_blue", ["#EBF2FA", "#0F4C81"]),
        "green": LinearSegmentedColormap.from_list("r_green", ["#EEF6EC", "#2E7D5B"]),
    }

    # Compute exact equal-weighted 9-atlas means matching Table 3
    raw_mat = np.full((len(methods_order), len(cols_spec)), np.nan)
    for r_i, (m_key, _, is_lim, is_orac) in enumerate(methods_order):
        b_set = [250, 500] if is_lim else [250, 500, 1000, 2000]
        sub = df_main[(df_main["method"] == m_key) & (df_main["m"].isin(b_set))]
        per_atlas = sub.groupby("dataset", as_index=False)[[c[0] for c in cols_spec]].mean()
        means = per_atlas[[c[0] for c in cols_spec]].mean(axis=0)
        for c_j, (c_col, _, _, _, _) in enumerate(cols_spec):
            raw_mat[r_i, c_j] = float(means[c_col])

    # Within-column min-max scaling strictly over the 12 label-free rows (rows 0..11)
    lf_mat = raw_mat[:12, :]
    norm_mat = np.zeros_like(lf_mat)
    for c_j, (_, _, higher_better, _, _) in enumerate(cols_spec):
        col_v = lf_mat[:, c_j]
        c_min, c_max = float(np.nanmin(col_v)), float(np.nanmax(col_v))
        denom = max(c_max - c_min, 1e-12)
        norm_mat[:, c_j] = (col_v - c_min) / denom if higher_better else (c_max - col_v) / denom

    ax_hm = fig.add_axes([0.015, 0.395, 0.970, 0.545])
    ax_hm.set_xlim(0.0, 1.0)
    ax_hm.set_ylim(-0.6, 13.7)
    ax_hm.axis("off")

    # Column x-positions inside [0.225, 0.985]
    col_xs = np.linspace(0.275, 0.915, len(cols_spec))
    # Category spanner bars at top
    spanners = [
        (col_xs[0] - 0.05, col_xs[0] + 0.05, "Geometry"),
        (col_xs[1] - 0.05, col_xs[1] + 0.05, "Clustering"),
        (col_xs[2] - 0.05, col_xs[3] + 0.05, "1-NN transfer"),
        (col_xs[4] - 0.05, col_xs[5] + 0.05, "Welch DE"),
    ]
    for sx0, sx1, sttl in spanners:
        ax_hm.text(0.5 * (sx0 + sx1), 13.45, sttl, fontsize=6.7, color=INK, ha="center", va="bottom")
        ax_hm.plot([sx0, sx1], [13.28, 13.28], color=AXIS_GRAY, lw=0.60)

    for c_j, (_, c_lbl, _, _, _) in enumerate(cols_spec):
        ax_hm.text(col_xs[c_j], 12.78, c_lbl, fontsize=6.4, color=AXIS_GRAY, ha="center", va="center")
    ax_hm.plot([0.005, 0.985], [12.42, 12.42], color=AXIS_GRAY, lw=0.65)

    for r_i, (m_key, m_disp, _, is_orac) in enumerate(methods_order):
        # Row y coordinate (top to bottom)
        yy = 11.82 - r_i * 0.89 - (0.22 if is_orac else 0.0)
        if is_orac:
            ax_hm.plot([0.005, 0.985], [yy + 0.56, yy + 0.56], color=AXIS_GRAY, lw=0.50, ls="--")
        elif r_i % 2 == 1:
            ax_hm.add_patch(mpl.patches.Rectangle((0.005, yy - 0.41), 0.980, 0.82, facecolor="#F8FAFC", edgecolor="none", zorder=0))

        # Signature mechanism color swatch + method name
        sw_col = NATURE_PAL.get(m_key, INK)
        ax_hm.scatter([0.018], [yy], marker="s", s=18, color=sw_col, zorder=3)
        ax_hm.text(0.034, yy, m_disp, fontsize=6.6, color=INK, va="center", ha="left")

        for c_j, (_, _, _, ramp_key, fmt_s) in enumerate(cols_spec):
            val = raw_mat[r_i, c_j]
            cx = col_xs[c_j]
            if is_orac:
                # Quarantined oracle: open circle without distorting label-free min-max ramp
                ax_hm.scatter([cx - 0.030], [yy], s=36, facecolor="#FFFFFF", edgecolor=NATURE_PAL["scValue"], linewidths=0.85, zorder=3)
            else:
                sc_val = float(norm_mat[r_i, c_j])
                # Area proportional to score with visible minimum circle for 0.0
                s_area = 10.0 + 78.0 * sc_val
                fill_c = ramps[ramp_key](0.12 + 0.88 * sc_val)
                ax_hm.scatter([cx - 0.030], [yy], s=s_area, facecolor=fill_c, edgecolor=AXIS_GRAY, linewidths=0.38, zorder=3)
            val_str = f"{val:.2f}" if (c_j == 0 and val >= 10.0) else fmt_s.format(val)
            ax_hm.text(cx - 0.008, yy, val_str, fontsize=6.1, color=INK, va="center", ha="left")

    ax_hm.plot([0.005, 0.985], [-0.46, -0.46], color=AXIS_GRAY, lw=0.65)
    ax_hm.text(0.010, -0.60, "Circle size & shade: within-column min–max over the 12 label-free methods (no cross-column weighting). Ordered DR lowers RLS Gram error to 0.375.",
               fontsize=5.7, color=MUTED_GRAY, va="top", ha="left")

    # --- BOTTOM PANELS b, c, d: Budget Scaling Curves ---
    panel_tag(fig, 0.012, 0.348, "b", "Bone marrow ARI")
    panel_tag(fig, 0.348, 0.348, "c", "Human lung ARI")
    panel_tag(fig, 0.680, 0.348, "d", "9-atlas all-class 1-NN F1")

    lf_all = df_main[df_main["stratum"] == "label_free"].copy()
    budgets_bcd = [250, 500, 1000, 2000, 4000, 8000]

    # b: Bone Marrow ARI vs m (± across-seed SEM)
    ax_b = fig.add_axes([0.072, 0.070, 0.238, 0.232]); despine(ax_b)
    bm_df = lf_all[lf_all["dataset"] == "bone_marrow"]
    for mn, col_y, lbl, clr, ls, mk in [
        ("RLS", "ari_w_1nn", "RLS + DR", NATURE_PAL["RLS-DesRaj"], "-", "D"),
        ("Uniform", "ari_unw_1nn", "Uniform", NATURE_PAL["Uniform"], ":", "o"),
        ("KernelHerding", "ari_unw_1nn", "KernelHerding", NATURE_PAL["KernelHerding"], "--", "<"),
        ("RLS", "ari_unw_1nn", "RLS (1/m)", NATURE_PAL["RLS-Raw"], "--", "s"),
        ("GeoSketch", "ari_unw_1nn", "GeoSketch", NATURE_PAL["GeoSketch"], "-.", "v"),
    ]:
        g = bm_df[bm_df["method"] == mn].groupby("m")[col_y].agg(["mean", "sem"]).reset_index()
        if mn == "KernelHerding":
            g = g[g["m"] <= 4000]
        mfc = "#FFFFFF" if mn == "Uniform" else clr
        ax_b.plot(g["m"], g["mean"], color=clr, ls=ls, marker=mk, markersize=2.9, markerfacecolor=mfc, markeredgewidth=0.7, lw=1.1, label=lbl)
        ax_b.fill_between(g["m"], g["mean"] - g["sem"], g["mean"] + g["sem"], color=clr, alpha=0.10)
    set_log_budget_ticks(ax_b, [250, 1000, 4000, 8000], fontsize=6.2)
    ax_b.set_ylim(0.08, 0.68)
    ax_b.set_xlabel("Sketch budget m", fontsize=6.8); ax_b.set_ylabel("Propagated ARI", fontsize=6.8, labelpad=2.0)
    ax_b.legend(frameon=False, fontsize=5.2, ncol=2, loc="upper left", handlelength=1.1, columnspacing=0.5, labelspacing=0.16)

    # c: Human Lung ARI vs m (± across-seed SEM)
    ax_c = fig.add_axes([0.405, 0.070, 0.238, 0.232]); despine(ax_c)
    lu_df = lf_all[lf_all["dataset"] == "lung"]
    for mn, col_y, lbl, clr, ls, mk in [
        ("RLS", "ari_unw_1nn", "RLS (1/m)", NATURE_PAL["RLS-Raw"], "-", "s"),
        ("Coreset", "ari_unw_1nn", "Coreset (1/m)", NATURE_PAL["Coreset"], "--", "^"),
        ("GeoSketch", "ari_unw_1nn", "GeoSketch", NATURE_PAL["GeoSketch"], "-.", "v"),
        ("RLS", "ari_w_1nn", "RLS + DR", NATURE_PAL["RLS-DesRaj"], "--", "D"),
        ("Uniform", "ari_unw_1nn", "Uniform", NATURE_PAL["Uniform"], ":", "o"),
    ]:
        g = lu_df[lu_df["method"] == mn].groupby("m")[col_y].agg(["mean", "sem"]).reset_index()
        mfc = "#FFFFFF" if mn == "Uniform" else clr
        ax_c.plot(g["m"], g["mean"], color=clr, ls=ls, marker=mk, markersize=2.9, markerfacecolor=mfc, markeredgewidth=0.7, lw=1.1, label=lbl)
        ax_c.fill_between(g["m"], g["mean"] - g["sem"], g["mean"] + g["sem"], color=clr, alpha=0.10)
    set_log_budget_ticks(ax_c, [250, 1000, 4000, 8000], fontsize=6.2)
    ax_c.set_ylim(0.39, 0.80)
    ax_c.set_xlabel("Sketch budget m", fontsize=6.8); ax_c.set_ylabel("Propagated ARI", fontsize=6.8, labelpad=2.0)
    ax_c.legend(frameon=False, fontsize=5.2, ncol=2, loc="lower right", handlelength=1.1, columnspacing=0.5, labelspacing=0.16)

    # d: Nine-Atlas All-Class Held-Out 1-NN Macro-F1 vs m (± across-atlas SEM, honest support stops)
    ax_d = fig.add_axes([0.742, 0.070, 0.238, 0.232]); despine(ax_d)
    f1_ds = lf_all.groupby(["dataset", "method", "m"], as_index=False)["f1_heldout_1nn"].mean()
    f1_9 = f1_ds.groupby(["method", "m"])["f1_heldout_1nn"].agg(["mean", "sem"]).reset_index()
    for mn, clr, ls, mk in [
        ("RLS", NATURE_PAL["RLS"], "-", "s"),
        ("Coreset", NATURE_PAL["Coreset"], "--", "^"),
        ("SeuratV5-Lev", NATURE_PAL["SeuratV5-Lev"], "-.", "D"),
        ("RP+FPS", NATURE_PAL["RP+FPS"], "--", "v"),
        ("KernelHerding", NATURE_PAL["KernelHerding"], ":", "<"),
        ("GeoSketch", NATURE_PAL["GeoSketch"], "-.", ">"),
        ("Uniform", NATURE_PAL["Uniform"], ":", "o"),
    ]:
        g = f1_9[f1_9["method"] == mn].sort_values("m")
        if mn in ("RP+FPS", "KernelHerding"):
            g = g[g["m"] <= 4000]
        mfc = "#FFFFFF" if mn == "Uniform" else clr
        ax_d.plot(g["m"], g["mean"], color=clr, ls=ls, marker=mk, markersize=2.8, markerfacecolor=mfc, markeredgewidth=0.7, lw=1.1, label=mn)
    set_log_budget_ticks(ax_d, [250, 1000, 4000, 8000], fontsize=6.2)
    ax_d.set_xlabel("Sketch budget m", fontsize=6.8); ax_d.set_ylabel("Held-out 1-NN Macro-F1", fontsize=6.8, labelpad=2.0)
    ax_d.legend(frameon=False, fontsize=5.3, loc="lower right", handlelength=1.3, labelspacing=0.16)

    save_nature_fig(fig, FIG_DIR / "fig3_nature_multitask_benchmark.pdf", PNG_DIR / "fig3_nature_multitask_benchmark.png")
    print("Built Figure 3 (fig3_nature_multitask_benchmark.pdf)")


# ============================================================================
# FIGURE 5: Center Allocation Switch (Theorem 4.4), Silhouette, Synthetic & Control
# ============================================================================
def build_figure_5():
    apply_nature_rc()
    fig = plt.figure(figsize=(6.0, 4.75), dpi=300)

    # a: Analytic 2D 3-site phase switch (Theorem 4.4)
    panel_tag(fig, 0.012, 0.982, "a", "Three-site 2-means switch (Theorem 4.4)")
    axa = fig.add_axes([0.085, 0.565, 0.375, 0.365]); despine(axa)
    u_2d = np.array([0.495, 0.495, 0.010])
    q_2d = np.array([2659149.0, 2580349.0, 1930302.0]) / 7169800.0
    al_grid = np.linspace(0.0, 1.0, 400)
    m_grid = (1.0 - al_grid)[:, None] * u_2d[None, :] + al_grid[:, None] * q_2d[None, :]
    J_AB = 4.0 * m_grid[:, 0] * m_grid[:, 1] / (m_grid[:, 0] + m_grid[:, 1])
    J_BC = 16.0 * m_grid[:, 1] * m_grid[:, 2] / (m_grid[:, 1] + m_grid[:, 2])
    axa.axvspan(0.218686, 1.0, color="#FDF3EE", alpha=0.75, zorder=0)
    axa.plot(al_grid, J_BC, color=NATURE_PAL["RLS-DesRaj"], lw=1.35, label="Bulk split {A | B U C} (ARI = 1)")
    axa.plot(al_grid, J_AB, color=NATURE_PAL["RLS-Raw"], lw=1.35, ls="--", label="Bulk merge {A U B | C} (ARI ≈ 0)")
    axa.axvline(0.218686, color=AXIS_GRAY, lw=0.70, ls=":")
    axa.text(0.245, 1.38, "Switch α* = 0.2187\n(1% site takes center)", fontsize=6.1, color=NATURE_PAL["RLS-Raw"])
    axa.set_xlabel("Uniform–leverage mixing weight α", fontsize=6.9)
    axa.set_ylabel("Weighted 2-means cost J(α)", fontsize=6.9)
    axa.legend(frameon=False, fontsize=5.9, loc="lower right", handlelength=1.5)

    # b: 9-Atlas PCA Silhouette Sensitivity to Bone Marrow
    panel_tag(fig, 0.518, 0.982, "b", "Silhouette sensitivity across 9 atlases")
    axb = fig.add_axes([0.590, 0.565, 0.385, 0.365]); despine(axb)
    m_sub = df_main[(df_main["m"].isin([250, 500, 1000, 2000, 4000])) & (df_main["method"].isin(["Uniform", "RLS"]))].groupby(["dataset", "method"], as_index=False)["ari_unw_1nn"].mean()
    p_m = m_sub.pivot(index="dataset", columns="method", values="ari_unw_1nn")
    p_m["margin"] = p_m["RLS"] - p_m["Uniform"]
    mg = df_meta.set_index("dataset").join(p_m[["margin"]], how="inner").reset_index()
    r_val, p_val = pearsonr(mg["discreteness_silhouette"], mg["margin"])
    mg_nbm = mg[mg["dataset"] != "bone_marrow"]
    r_nbm, p_nbm = pearsonr(mg_nbm["discreteness_silhouette"], mg_nbm["margin"])
    axb.axhline(0.0, color=AXIS_GRAY, lw=0.55, ls="--")
    axb.scatter(mg["discreteness_silhouette"], mg["margin"], s=26, color=NATURE_PAL["RLS"], zorder=4)
    place_non_overlapping_labels(
        axb,
        mg["discreteness_silhouette"].values,
        mg["margin"].values,
        [d.replace("_", " ").title() for d in mg["dataset"].values],
        fontsize=5.9,
        pad_frac=(0.14, 0.25, 0.14, 0.22),
    )
    xs_fit = np.linspace(mg["discreteness_silhouette"].min() - 0.008, mg["discreteness_silhouette"].max() + 0.015, 50)
    slp, icp = np.polyfit(mg["discreteness_silhouette"], mg["margin"], 1)
    axb.plot(xs_fit, slp * xs_fit + icp, color=NATURE_PAL["RLS-Raw"], lw=1.0, ls=":", label=f"All 9 (r = {r_val:.2f}, p = {p_val:.2f})")
    xs_nbm = np.linspace(mg_nbm["discreteness_silhouette"].min() - 0.008, mg_nbm["discreteness_silhouette"].max() + 0.015, 50)
    slp2, icp2 = np.polyfit(mg_nbm["discreteness_silhouette"], mg_nbm["margin"], 1)
    axb.plot(xs_nbm, slp2 * xs_nbm + icp2, color=NATURE_PAL["OrderedDR"], lw=1.0, ls="-.", label=f"Excl. Marrow (r = {r_nbm:.2f}, p = {p_nbm:.2f})")
    axb.set_xlabel("5,000-cell PCA silhouette score", fontsize=6.9)
    axb.set_ylabel("Raw RLS − Uniform ARI", fontsize=6.9)
    axb.legend(frameon=False, fontsize=5.8, loc="upper left", handlelength=1.4)

    # c: 50D Four-Mechanism Synthetic Grid
    panel_tag(fig, 0.012, 0.468, "c", "50-PC synthetic center-allocation mechanisms")
    axc = fig.add_axes([0.085, 0.080, 0.375, 0.340]); despine(axc)
    g_hj = df_synth[df_synth["mechanism"] == "centroid_hijacking_bulk_periphery_m500"].groupby("param")[["margin_unw", "margin_w"]].agg(["mean", "sem"]).reset_index()
    axc.axhline(0.0, color=AXIS_GRAY, lw=0.55)
    axc.plot(g_hj["param"], g_hj[("margin_unw", "mean")], marker="s", markersize=3.2, lw=1.25, color=NATURE_PAL["RLS-Raw"], label="Mech. (iv) Raw RLS − Unif. (1-NN)")
    axc.fill_between(g_hj["param"], g_hj[("margin_unw", "mean")] - g_hj[("margin_unw", "sem")], g_hj[("margin_unw", "mean")] + g_hj[("margin_unw", "sem")], color=NATURE_PAL["RLS-Raw"], alpha=0.12)
    axc.plot(g_hj["param"], g_hj[("margin_w", "mean")], marker="D", markersize=3.2, lw=1.25, color=NATURE_PAL["RLS-DesRaj"], label="Mech. (iv) Wt. RLS (direct) − Unif.")
    axc.fill_between(g_hj["param"], g_hj[("margin_w", "mean")] - g_hj[("margin_w", "sem")], g_hj[("margin_w", "mean")] + g_hj[("margin_w", "sem")], color=NATURE_PAL["RLS-DesRaj"], alpha=0.12)
    for m_tag, lbl_m, clr_m, ls_m in [
        ("iso_overmerge_m500", "Mech. (i) Isotropic min (−0.001)", NATURE_PAL["Uniform"], ":"),
        ("branching_trajectory_m500", "Mech. (iii) Branching min (−0.035)", NATURE_PAL["GeoSketch"], "--"),
    ]:
        gm = df_synth[df_synth["mechanism"] == m_tag].groupby("param")["margin_unw"].mean()
        if not gm.empty:
            axc.axhline(float(gm.min()), color=clr_m, lw=0.85, ls=ls_m, label=lbl_m)
    axc.set_xlabel("Peripheral tail-PC radius (n = 30,000, m = 500)", fontsize=6.8)
    axc.set_ylabel("ARI difference vs. Uniform", fontsize=6.9)
    axc.set_ylim(-0.37, 0.22)
    axc.legend(frameon=False, fontsize=5.5, loc="lower left", handlelength=1.4, labelspacing=0.2)

    # d: V5 Bone Marrow Weight-Permutation Control (Cleveland Multi-Dot Comparison)
    panel_tag(fig, 0.518, 0.468, "d", "Bone marrow weight-permutation control (50 runs)")
    axd = fig.add_axes([0.655, 0.080, 0.320, 0.340]); despine(axd)
    bm_rls = df_main[(df_main["dataset"] == "bone_marrow") & (df_main["method"] == "RLS") & (df_main["m"].isin([250, 500, 1000, 2000, 4000]))]
    bm_uni = df_main[(df_main["dataset"] == "bone_marrow") & (df_main["method"] == "Uniform") & (df_main["m"].isin([250, 500, 1000, 2000, 4000]))]

    metrics_d = [
        ("High-lev. centers\n(fraction of 18) ($\\downarrow$)", bm_rls["n_high_lev_ctrs_unw"].mean() / 18.0, np.nan, bm_rls["n_high_lev_ctrs_w"].mean() / 18.0, bm_uni["n_high_lev_ctrs_unw"].mean() / 18.0),
        ("Bulk coalescence ($\\downarrow$)", bm_rls["co_bulk_unw"].mean(), np.nan, bm_rls["co_bulk_w"].mean(), bm_uni["co_bulk_unw"].mean()),
        ("Propagated ARI ($\\uparrow$)", bm_rls["ari_unw_1nn"].mean(), bm_rls["ari_wperm_1nn"].mean(), bm_rls["ari_w_1nn"].mean(), bm_uni["ari_unw_1nn"].mean()),
        ("Direct center ARI ($\\uparrow$)", bm_rls["ari_unw_ctr"].mean(), bm_rls["ari_wperm_ctr"].mean(), bm_rls["ari_w_ctr"].mean(), bm_uni["ari_unw_ctr"].mean()),
    ]
    for yi, (_, v_raw, v_prm, v_dr, v_uni) in enumerate(metrics_d):
        vals_fin = [v for v in (v_raw, v_prm, v_dr, v_uni) if np.isfinite(v)]
        axd.plot([min(vals_fin), max(vals_fin)], [yi, yi], color="#CBD5E1", lw=1.1, zorder=1)
        axd.scatter([v_raw], [yi], marker="s", s=26, color=NATURE_PAL["RLS-Raw"], zorder=4, label="RLS equal ($1/m$)" if yi == 3 else None)
        if np.isfinite(v_prm):
            axd.scatter([v_prm], [yi], marker="^", s=26, color=NATURE_PAL["RP+FPS"], zorder=4, label="RLS permuted wt." if yi == 3 else None)
        axd.scatter([v_dr], [yi], marker="D", s=26, color=NATURE_PAL["RLS-DesRaj"], zorder=5, label="RLS + Ordered DR" if yi == 3 else None)
        axd.scatter([v_uni], [yi], marker="o", s=26, facecolor="#FFFFFF", edgecolor=NATURE_PAL["Uniform"], linewidths=0.9, zorder=4, label="Uniform" if yi == 3 else None)

    axd.set_yticks(range(len(metrics_d)))
    axd.set_yticklabels([m[0] for m in metrics_d], fontsize=6.3)
    axd.set_xlabel("5-budget × 10-seed mean score", fontsize=6.9)
    axd.set_xlim(0.10, 0.56)
    axd.set_ylim(-1.35, 3.65)
    axd.legend(frameon=False, fontsize=5.4, ncol=2, loc="lower left", handlelength=0.8, columnspacing=0.6, labelspacing=0.18)

    save_nature_fig(fig, FIG_DIR / "fig5_nature_hijacking_mechanisms.pdf", PNG_DIR / "fig5_nature_hijacking_mechanisms.png")
    print("Built Figure 5 (fig5_nature_hijacking_mechanisms.pdf)")


# ============================================================================
# FIGURE 6: Coverage-Spillover Decomposition & Runtime Pareto Across 13 Samplers
# ============================================================================
def build_figure_6():
    apply_nature_rc()
    fig = plt.figure(figsize=(6.0, 4.85), dpi=300)

    m250 = df_main[(df_main["m"] == 250) & (df_main["stratum"] == "label_free")].groupby(["dataset", "method"], as_index=False).mean(numeric_only=True)
    g250 = m250.groupby("method", as_index=False).mean(numeric_only=True)
    ord_m = [m for m in ["Coreset", "RLS", "SeuratV5-Lev", "RP+FPS", "Treehopper", "scSampler-B1", "Hopper", "scSampler-B16", "GeoSketch", "Coreset-FL", "KernelHerding", "Uniform"] if m in g250["method"].values]
    g_ord = g250.set_index("method").loc[ord_m]

    # a: Two-term rare F1 deficit split at m = 250
    panel_tag(fig, 0.012, 0.982, "a", "Rare (<2%) F1 deficit decomposition (m = 250)")
    axa = fig.add_axes([0.155, 0.555, 0.310, 0.350]); despine(axa)
    yp = np.arange(len(ord_m))[::-1]
    tot_def = 1.0 - g_ord["rare_f1_heldout_1nn"].to_numpy()
    v_abs = 1.0 - g_ord["rare_recall_2pct"].to_numpy()
    covered = tot_def - v_abs
    axa.barh(yp, v_abs, height=0.60, color="#64748B", label="Absent ($M_c$)")
    axa.barh(yp, covered, left=v_abs, height=0.60, color="#2B8CBE", label="Covered deficit")
    axa.set_yticks(yp)
    axa.set_yticklabels(ord_m, fontsize=6.2)
    axa.set_xlabel("Mean rare F1 deficit ($1 - F_1$)", fontsize=6.9)
    axa.set_xlim(0.0, 0.64)
    axa.legend(frameon=False, fontsize=5.7, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, handlelength=1.0, columnspacing=0.8)

    # b: Rare Presence vs 1 - Mean Rare Precision at m = 250
    panel_tag(fig, 0.518, 0.982, "b", "Rare presence vs. precision loss (m = 250)")
    axb = fig.add_axes([0.595, 0.555, 0.380, 0.365]); despine(axb)
    xs_b = (100.0 * g_ord["rare_recall_2pct"]).to_numpy()
    ys_b = (1.0 - g_ord["rare_prec_heldout_1nn"]).to_numpy()
    for mn, xb, yb in zip(ord_m, xs_b, ys_b):
        clr = NATURE_PAL.get(mn, INK)
        mfc = "#FFFFFF" if mn == "Uniform" else clr
        axb.scatter([xb], [yb], s=24, facecolor=mfc, edgecolor=clr, linewidths=0.85, zorder=4)
    place_non_overlapping_labels(axb, xs_b, ys_b, ord_m, fontsize=5.8, pad_frac=(0.15, 0.26, 0.14, 0.16))
    axb.set_xlabel("Rare (<2%) sketch presence $1 - M_c$ (%)", fontsize=6.9)
    axb.set_ylabel("$1 -$ mean rare precision", fontsize=6.9)

    # c: Global Sketch TV vs Held-Out 1-NN Macro-F1 at m = 250
    panel_tag(fig, 0.012, 0.468, "c", "Global sketch TV vs. 1-NN accuracy (m = 250)")
    axc = fig.add_axes([0.090, 0.080, 0.375, 0.340]); despine(axc)
    xs_c = g_ord["tv_unw"].to_numpy()
    ys_c = g_ord["f1_heldout_1nn"].to_numpy()
    for mn, xc, yc in zip(ord_m, xs_c, ys_c):
        clr = NATURE_PAL.get(mn, INK)
        mfc = "#FFFFFF" if mn == "Uniform" else clr
        axc.scatter([xc], [yc], s=24, facecolor=mfc, edgecolor=clr, linewidths=0.85, zorder=4)
    place_non_overlapping_labels(axc, xs_c, ys_c, ord_m, fontsize=5.8, pad_frac=(0.18, 0.30, 0.14, 0.16))
    axc.set_xlabel("Global composition $\\mathrm{TV}(\\hat{f}_S, f)$", fontsize=6.9)
    axc.set_ylabel("Held-out 1-NN Macro-F1", fontsize=6.9)

    # d: Sampler Time vs Rare 1-NN F1 (m in {250, 500}, paired seeds 0..5, 13 methods incl. scValue Oracle)
    panel_tag(fig, 0.518, 0.468, "d", "Sampler runtime vs. rare transfer (13 methods)")
    axd = fig.add_axes([0.595, 0.080, 0.380, 0.340]); despine(axd)
    g_par = df_main[(df_main["m"].isin([250, 500])) & (df_main["seed"] < 6)].groupby(["dataset", "method"], as_index=False).mean(numeric_only=True).groupby("method", as_index=False).mean(numeric_only=True)
    axd.set_xscale("log")
    xs_d, ys_d, lbls_d = [], [], []
    for _, rw in g_par.iterrows():
        mn = rw["method"]
        if mn == "Coreset-NoGuard":
            continue
        xd = max(float(rw["sample_sec"]), 1e-4)
        yd = float(rw["rare_f1_heldout_1nn"])
        clr = NATURE_PAL.get(mn, INK)
        mk = "*" if mn == "scValue" else "o"
        sz = 46 if mn == "scValue" else 24
        mfc = "#FFFFFF" if mn == "Uniform" else clr
        axd.scatter([xd], [yd], s=sz, marker=mk, facecolor=mfc, edgecolor=clr, linewidths=0.85, zorder=4)
        xs_d.append(xd); ys_d.append(yd); lbls_d.append("scValue‡" if mn == "scValue" else mn)
    place_non_overlapping_labels(axd, xs_d, ys_d, lbls_d, x_log=True, fontsize=5.8, pad_frac=(0.14, 0.28, 0.14, 0.16))
    axd.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    axd.minorticks_off()
    axd.set_xlabel("Sampler time per run (s, log; floor 10⁻⁴ s)", fontsize=6.8)
    axd.set_ylabel("Rare (<2%) 1-NN Macro-F1", fontsize=6.9)

    save_nature_fig(fig, FIG_DIR / "fig6_nature_coverage_spillover.pdf", PNG_DIR / "fig6_nature_coverage_spillover.png")
    print("Built Figure 6 (fig6_nature_coverage_spillover.pdf)")


# ============================================================================
# FIGURE 7: Differential Expression Marker-Gene Overlap & 85-Fold Donor Audit
# ============================================================================
def build_figure_7():
    apply_nature_rc()
    fig = plt.figure(figsize=(6.0, 4.70), dpi=300)

    de_df = df_main[(df_main["stratum"] == "label_free") & (df_main["m"] <= 4000)].groupby(["dataset", "method", "m"], as_index=False)[
        ["de_rare_top25_unw", "de_common_top25_unw", "de_rare_top25_w", "de_common_top25_w"]
    ].mean().groupby(["method", "m"], as_index=False).mean(numeric_only=True)
    bs_d = sorted(de_df["m"].unique())

    # a: Rare (<2%) top-25 Welch marker overlap
    panel_tag(fig, 0.012, 0.982, "a", "Rare (<2%) top-25 Welch marker overlap")
    axa = fig.add_axes([0.088, 0.565, 0.375, 0.365]); despine(axa)
    for mn, ls, mk in [("RLS", "-", "s"), ("Coreset", "--", "^"), ("Coreset-FL", "-.", "D"), ("RP+FPS", "--", "v"), ("GeoSketch", "-.", ">"), ("KernelHerding", ":", "<"), ("Uniform", ":", "o")]:
        g = de_df[de_df["method"] == mn].sort_values("m")
        clr = NATURE_PAL[mn]
        mfc = "#FFFFFF" if mn == "Uniform" else clr
        axa.plot(g["m"], g["de_rare_top25_unw"], label=mn, color=clr, ls=ls, marker=mk, markersize=3.0, markerfacecolor=mfc, markeredgewidth=0.75, lw=1.15)
    set_log_budget_ticks(axa, bs_d, fontsize=6.4)
    axa.set_xlabel("Sketch budget m", fontsize=6.9); axa.set_ylabel("Rare top-25 overlap", fontsize=6.9)
    axa.legend(frameon=False, fontsize=5.7, ncol=2, loc="lower right", handlelength=1.4, columnspacing=0.7)

    # b: Common (>=2%) top-25 Welch marker overlap
    panel_tag(fig, 0.518, 0.982, "b", "Common (≥2%) top-25 Welch marker overlap")
    axb = fig.add_axes([0.590, 0.565, 0.385, 0.365]); despine(axb)
    for mn, ls, mk in [("Uniform", ":", "o"), ("KernelHerding", ":", "<"), ("RLS", "-", "s"), ("Coreset", "--", "^"), ("Coreset-FL", "-.", "D"), ("RP+FPS", "--", "v"), ("GeoSketch", "-.", ">")]:
        g = de_df[de_df["method"] == mn].sort_values("m")
        clr = NATURE_PAL[mn]
        mfc = "#FFFFFF" if mn == "Uniform" else clr
        axb.plot(g["m"], g["de_common_top25_unw"], label=mn, color=clr, ls=ls, marker=mk, markersize=3.0, markerfacecolor=mfc, markeredgewidth=0.75, lw=1.15)
    set_log_budget_ticks(axb, bs_d, fontsize=6.4)
    axb.set_xlabel("Sketch budget m", fontsize=6.9); axb.set_ylabel("Common top-25 overlap", fontsize=6.9)
    axb.legend(frameon=False, fontsize=5.7, ncol=2, loc="lower right", handlelength=1.4, columnspacing=0.7)

    # c: Unweighted vs Kish-n_eff Des Raj Weighted Welch on Common Types
    panel_tag(fig, 0.012, 0.468, "c", "Kish-$n_{\\mathrm{eff}}$ weighted vs. unweighted Welch")
    axc = fig.add_axes([0.088, 0.080, 0.375, 0.340]); despine(axc)
    for mn, c_unw, c_w in [("RLS", NATURE_PAL["RLS-Raw"], NATURE_PAL["RLS-DesRaj"]), ("Coreset-FL", NATURE_PAL["Coreset-FL"], NATURE_PAL["OrderedDR"])]:
        g = de_df[de_df["method"] == mn].sort_values("m")
        axc.plot(g["m"], g["de_common_top25_w"], color=c_w, lw=1.2, marker="D", markersize=3.0, label=f"{mn} + Kish-$n_{{\\mathrm{{eff}}}}$ DR")
        axc.plot(g["m"], g["de_common_top25_unw"], color=c_unw, lw=1.1, ls="--", marker="o", markersize=2.9, label=f"{mn} unweighted")
    set_log_budget_ticks(axc, bs_d, fontsize=6.4)
    axc.set_xlabel("Sketch budget m", fontsize=6.9); axc.set_ylabel("Common top-25 overlap", fontsize=6.9)
    axc.legend(frameon=False, fontsize=5.7, loc="lower right", handlelength=1.4)

    # d: 85-Fold Held-Out Donor Marker Validation (Cleveland Connected Dot-Plot at m = 1,000)
    panel_tag(fig, 0.518, 0.468, "d", "85-fold held-out donor DE (m = 1,000)")
    axd = fig.add_axes([0.640, 0.080, 0.335, 0.340]); despine(axd)
    de_hier = compute_hierarchical_lodo_de(df_lodo, data["reg"])
    lk = ["dataset", "donor_fold"]
    r_reg = data["reg"].rename(columns={"benchmark_key": "dataset", "query_unit_id": "donor_fold"}).sort_values(lk).reset_index(drop=True)
    P_w = np.zeros(len(r_reg), dtype=np.float64)
    n_ds = r_reg["dataset"].nunique()
    for _, sub_r in r_reg.groupby("dataset"):
        n_st = sub_r["stratum"].nunique()
        for _, ss_r in sub_r.groupby("stratum"):
            P_w[ss_r.index] = 1.0 / (n_ds * n_st * len(ss_r))
    tb_tr = df_lodo[(df_lodo["m"] == 1000) & (df_lodo["seed"] < 3)].pivot_table(index=lk, columns="method", values="de_train_rare_m1000").reindex(pd.MultiIndex.from_frame(r_reg[lk]))
    ms_show = [m for m in ["RLS", "Coreset", "RP+FPS", "Coreset-FL", "GeoSketch", "KernelHerding", "Uniform"] if m in de_hier.index and np.isfinite(de_hier.loc[m, "de_heldout_donor_rare_m1000"])]
    yp_d = np.arange(len(ms_show))[::-1]
    for yi, mn in zip(yp_d, ms_show):
        v_tr = float(P_w @ tb_tr[mn].to_numpy())
        v_hr = float(de_hier.loc[mn, "de_heldout_donor_rare_m1000"])
        v_hc = float(de_hier.loc[mn, "de_heldout_donor_comm_m1000"])
        axd.plot([v_hr, v_hc], [yi, yi], color="#CBD5E1", lw=1.0, zorder=1)
        axd.scatter([v_hr], [yi], marker="o", s=24, color=NATURE_PAL["OrderedDR"], zorder=4, label="Rare vs. held-out donor" if yi == yp_d[0] else None)
        axd.scatter([v_tr], [yi], marker="s", s=20, facecolor="#FFFFFF", edgecolor=NATURE_PAL["RLS"], linewidths=0.85, zorder=4, label="Rare vs. training pool" if yi == yp_d[0] else None)
        axd.scatter([v_hc], [yi], marker="D", s=22, color=NATURE_PAL["GeoSketch"], zorder=4, label="Common vs. held-out" if yi == yp_d[0] else None)
    axd.set_yticks(yp_d); axd.set_yticklabels(ms_show, fontsize=6.3)
    axd.set_xlabel("Hierarchical top-25 overlap", fontsize=6.9)
    axd.set_xlim(0.16, 0.58)
    axd.set_ylim(-0.65, len(ms_show) + 0.85)
    axd.legend(frameon=False, fontsize=5.3, loc="upper center", handlelength=0.8, labelspacing=0.16)

    save_nature_fig(fig, FIG_DIR / "fig7_nature_de_markers.pdf", PNG_DIR / "fig7_nature_de_markers.png")
    print("Built Figure 7 (fig7_nature_de_markers.pdf)")


# ============================================================================
# FIGURE 8: 85-Fold Donor Forest, 10-Track External Dumbbell & 2.06M Scaling
# ============================================================================
def build_figure_8():
    apply_nature_rc()
    fig = plt.figure(figsize=(6.0, 4.85), dpi=300)

    # a: 85-Fold Held-Out Donor Reweighting Forest Plot (65 clusters, pointwise + simultaneous max-t)
    panel_tag(fig, 0.012, 0.982, "a", "85-fold held-out donor ΔF1 vs. Uniform")
    axa = fig.add_axes([0.160, 0.555, 0.310, 0.375]); despine(axa)
    bt = df_boot[df_boot["metric"] == "f1_1nn_tight"].sort_values("delta_vs_uniform", ascending=True)
    yp = np.arange(len(bt))
    axa.axvline(0.0, color=AXIS_GRAY, lw=0.55, ls="--")
    for yi, (_, rw) in enumerate(bt.iterrows()):
        clr = NATURE_PAL.get(rw["method"], NATURE_PAL["RLS"])
        axa.plot([rw["simul_ci95_lo"], rw["simul_ci95_hi"]], [yi, yi], color=clr, lw=0.95, zorder=3)
        axa.plot([rw["pw_ci95_lo"], rw["pw_ci95_hi"]], [yi, yi], color=clr, lw=2.4, alpha=0.42, zorder=2)
        axa.scatter([rw["delta_vs_uniform"]], [yi], color=clr, s=22, zorder=4)
    axa.set_yticks(yp)
    axa.set_yticklabels([m + ("‡" if m == "Hopper" else "") for m in bt["method"].values], fontsize=6.2)
    axa.set_xlabel("Paired 1-NN ΔF1 (thick: 95% PW; thin: max-t)", fontsize=6.6)

    # b: 10-Track External Cross-Atlas Transfer (Cleveland Dumbbell Plot on shared m in {250, 500})
    panel_tag(fig, 0.518, 0.982, "b", "10-track external cross-atlas transfer")
    axb = fig.add_axes([0.645, 0.555, 0.330, 0.375]); despine(axb)
    eg = df_ext[df_ext["m"].isin([250, 500])].groupby(["dataset", "external_track", "method"], as_index=False).mean(numeric_only=True).groupby("method", as_index=False).mean(numeric_only=True)
    ms_e = [m for m in ["RLS", "Treehopper", "Coreset", "SeuratV5-Lev", "Coreset-FL", "RP+FPS", "GeoSketch", "KernelHerding", "Hopper", "scSampler-B16", "Uniform"] if m in eg["method"].values]
    eg_s = eg.set_index("method").loc[ms_e]
    yp_e = np.arange(len(ms_e))[::-1]
    for yi, mn in zip(yp_e, ms_e):
        v_all = float(eg_s.loc[mn, "f1_1nn"])
        v_rare = float(eg_s.loc[mn, "rare_f1_1nn"])
        axb.plot([v_rare, v_all], [yi, yi], color="#CBD5E1", lw=1.05, zorder=1)
        axb.scatter([v_rare], [yi], marker="o", s=22, color=NATURE_PAL["OrderedDR"], zorder=3, label="Rare (<2%) CL" if yi == yp_e[0] else None)
        axb.scatter([v_all], [yi], marker="s", s=22, color=NATURE_PAL["RLS"], zorder=4, label="All shared CL" if yi == yp_e[0] else None)
    axb.set_yticks(yp_e); axb.set_yticklabels(ms_e, fontsize=6.1)
    axb.set_xlabel("External 1-NN Macro-F1 (m in {250, 500})", fontsize=6.6)
    axb.set_xlim(0.18, 0.45)
    axb.set_ylim(-1.95, len(ms_e) - 0.3)
    axb.legend(frameon=False, fontsize=5.5, ncol=2, loc="lower left", handlelength=0.8, columnspacing=0.7)

    # c & d: Million-Cell Scaling (AIDA 1.06M + Embryo 1.00M, conflict-free budgets)
    df_1m_clean = df_1m[df_1m["m"].isin([500, 1000, 2000, 10000, 20000])].copy()
    both_c = df_1m_clean.groupby(["method", "m"])["dataset"].nunique()
    valid_mm = set(both_c[both_c == 2].index.tolist())
    df_1m_pair = df_1m_clean[df_1m_clean.set_index(["method", "m"]).index.isin(valid_mm)].copy()
    m1_agg = df_1m_pair.groupby(["dataset", "method", "m"], as_index=False).mean(numeric_only=True).groupby(["method", "m"], as_index=False).mean(numeric_only=True)
    bs_1m = sorted(m1_agg["m"].unique())

    panel_tag(fig, 0.012, 0.465, "c", "2.06M-cell ultra-rare (<0.1%) transfer")
    axc = fig.add_axes([0.088, 0.080, 0.378, 0.338]); despine(axc)
    for mn, ls, mk in [("Treehopper", "-.", "D"), ("Coreset", "--", "^"), ("RLS", "-", "s"), ("Coreset-FL", "-.", "<"), ("SeuratV5-Lev", "--", ">"), ("GeoSketch", "-.", "v"), ("Uniform", ":", "o")]:
        g = m1_agg[m1_agg["method"] == mn].sort_values("m")
        if not g.empty:
            clr = NATURE_PAL[mn]
            mfc = "#FFFFFF" if mn == "Uniform" else clr
            axc.plot(g["m"], g["ultrarare01_f1_1nn"], label=mn, color=clr, ls=ls, marker=mk, markersize=3.0, markerfacecolor=mfc, markeredgewidth=0.75, lw=1.15)
    set_log_budget_ticks(axc, bs_1m, fontsize=6.2)
    axc.set_xlabel("Sketch budget m on 1M+ cohorts", fontsize=6.8)
    axc.set_ylabel("Ultra-rare (<0.1%) 1-NN F1", fontsize=6.9)
    axc.legend(frameon=False, fontsize=5.5, ncol=2, loc="lower right", handlelength=1.3, columnspacing=0.6)

    panel_tag(fig, 0.518, 0.465, "d", "Million-cell sampler runtime scaling")
    axd = fig.add_axes([0.595, 0.080, 0.380, 0.338]); despine(axd)
    for mn, ls, mk in [("GeoSketch", "-.", "v"), ("Treehopper", "-.", "D"), ("Coreset-FL", "-.", "<"), ("Coreset", "--", "^"), ("RLS", "-", "s"), ("scSampler-B16", "--", "P"), ("SeuratV5-Lev", "--", ">"), ("Uniform", ":", "o")]:
        g = m1_agg[m1_agg["method"] == mn].sort_values("m")
        if not g.empty:
            clr = NATURE_PAL[mn]
            mfc = "#FFFFFF" if mn == "Uniform" else clr
            axd.plot(g["m"], np.maximum(g["sample_sec"], 1e-3), label=mn, color=clr, ls=ls, marker=mk, markersize=2.9, markerfacecolor=mfc, markeredgewidth=0.75, lw=1.15)
    set_log_budget_ticks(axd, bs_1m, fontsize=6.2)
    axd.set_yscale("log")
    axd.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    axd.set_xlabel("Sketch budget m on 1M+ cohorts", fontsize=6.8)
    axd.set_ylabel("Sampler time (s, log; floor 10⁻³ s)", fontsize=6.8)
    axd.legend(frameon=False, fontsize=5.3, ncol=2, loc="center right", bbox_to_anchor=(1.0, 0.34), handlelength=1.2, columnspacing=0.6)

    save_nature_fig(fig, FIG_DIR / "fig8_nature_generalization_million.pdf", PNG_DIR / "fig8_nature_generalization_million.png")
    print("Built Figure 8 (fig8_nature_generalization_million.pdf)")


# ============================================================================
# FIGURE 9: Law x Measure Mixing Sweeps & Query-Projected Ville Audits
# ============================================================================
def build_figure_9():
    apply_nature_rc()
    fig = plt.figure(figsize=(6.0, 4.75), dpi=300)

    al_sub = df_al[(df_al["sweep_type"] == "alpha_law_measure") & (df_al["m"] == 1000)].groupby(["dataset", "alpha", "law"], as_index=False).mean(numeric_only=True).groupby(["alpha", "law"], as_index=False).mean(numeric_only=True)

    # a: Spectral Error vs alpha across 3 sampling laws (m = 1,000)
    panel_tag(fig, 0.012, 0.982, "a", "Whitened Gram error across α (m = 1,000)")
    axa = fig.add_axes([0.090, 0.565, 0.375, 0.365]); despine(axa)
    for law_n, disp_law, clr_l, mk, w_lbl in [
        ("successive", "Successive", NATURE_PAL["RLS-DesRaj"], "D", "Ordered DR"),
        ("pivotal", "Pivotal", NATURE_PAL["OrderedDR"], "^", "Horvitz–Thompson"),
        ("iid", "i.i.d.", NATURE_PAL["KernelHerding"], "o", "Hansen–Hurwitz"),
    ]:
        g = al_sub[al_sub["law"] == law_n].sort_values("alpha")
        axa.plot(g["alpha"], g["spec_err_w"], color=clr_l, marker=mk, markersize=3.0, lw=1.2, label=f"{disp_law} + {w_lbl}")
        axa.plot(g["alpha"], g["spec_err_unw"], color=clr_l, marker=mk, markersize=2.6, markerfacecolor="#FFFFFF", lw=1.0, ls="--", alpha=0.8, label=f"{disp_law} raw ($1/m$)")
    axa.set_xlabel("Uniform–leverage mixing α (9 atlases)", fontsize=6.9)
    axa.set_ylabel("Whitened Gram op.-norm error", fontsize=6.9)
    axa.legend(frameon=False, fontsize=5.3, loc="upper left", handlelength=1.3, labelspacing=0.18)

    # b: Downstream 1-NN, Ridge & Propagated ARI across alpha (m = 1,000)
    panel_tag(fig, 0.518, 0.982, "b", "Downstream response across α (m = 1,000)")
    axb = fig.add_axes([0.592, 0.565, 0.383, 0.365]); despine(axb)
    g_s = al_sub[al_sub["law"] == "successive"].sort_values("alpha")
    axb.plot(g_s["alpha"], g_s["f1_heldout_1nn"], color=NATURE_PAL["RLS"], marker="s", markersize=3.0, lw=1.2, label="1-NN Macro-F1")
    axb.plot(g_s["alpha"], g_s["f1_heldout_ridge_unw"], color=NATURE_PAL["RLS-Raw"], marker="o", markersize=2.8, ls="--", lw=1.1, label="Ridge raw (1/m)")
    axb.plot(g_s["alpha"], g_s["f1_heldout_ridge_w"], color=NATURE_PAL["OrderedDR"], marker="D", markersize=3.0, lw=1.2, label="Ridge + Ordered DR")
    axb.plot(g_s["alpha"], g_s["ari_unw_1nn"], color=NATURE_PAL["GeoSketch"], marker="v", markersize=2.9, ls=":", lw=1.1, label="Propagated ARI raw")
    axb.plot(g_s["alpha"], g_s["ari_w_1nn"], color=NATURE_PAL["RLS-DesRaj"], marker="^", markersize=3.0, ls="-.", lw=1.15, label="Propagated ARI + DR")
    axb.set_xlabel("Uniform–leverage mixing α (9 atlases)", fontsize=6.9)
    axb.set_ylabel("9-atlas mean task score", fontsize=6.9)
    axb.set_ylim(0.42, 0.76)
    axb.legend(frameon=False, fontsize=5.4, ncol=2, loc="center right", bbox_to_anchor=(1.0, 0.74), handlelength=1.2, columnspacing=0.6)

    # c: In-Atlas Ville Agreement Certification (46,080 evaluations/budget)
    panel_tag(fig, 0.012, 0.468, "c", "In-atlas Ville certification (46,080 evals/budget)")
    axc = fig.add_axes([0.090, 0.080, 0.375, 0.340]); despine(axc)
    cg = df_cert.groupby(["law", "m"], as_index=False).sum(numeric_only=True)
    cg["agree_pct"] = 100.0 * cg["emp_agree_count"] / cg["n_queries"]
    cg["ville_pct"] = 100.0 * cg["ville_cert_count"] / cg["n_queries"]
    cg["v3_pct"] = 100.0 * cg["v3_cert_count"] / cg["n_queries"]
    g_hh = cg[cg["law"] == "iid_HH"].sort_values("m")
    axc.plot(g_hh["m"], g_hh["agree_pct"], color=NATURE_PAL["Uniform"], ls=":", lw=1.0, label="Empirical full-ridge agreement")
    for arm_c, lbl_c, clr_c, ls_c, mk_c in [
        ("successive_DesRaj", "Ville: Successive + DR", NATURE_PAL["RLS-DesRaj"], "-", "D"),
        ("successive_raw", "Ville: Successive raw", NATURE_PAL["RLS"], "--", "s"),
        ("iid_HH", "Ville: i.i.d. + HH", NATURE_PAL["KernelHerding"], "-.", "o"),
    ]:
        g = cg[cg["law"] == arm_c].sort_values("m")
        if not g.empty:
            axc.plot(g["m"], g["ville_pct"], color=clr_c, ls=ls_c, marker=mk_c, markersize=3.0, lw=1.2, label=lbl_c)
    axc.plot(g_hh["m"], g_hh["v3_pct"], color=NATURE_PAL["RLS-Raw"], ls="--", marker="x", markersize=3.4, lw=1.15, label="HH op.-norm bound (0.0%)")
    set_log_budget_ticks(axc, sorted(cg["m"].unique()), fontsize=5.9)
    axc.set_ylim(-4, 104)
    axc.set_xlabel("Revealed label budget m", fontsize=6.9)
    axc.set_ylabel("Certified / agreeing queries (%)", fontsize=6.9)
    axc.legend(frameon=False, fontsize=5.1, loc="upper left", bbox_to_anchor=(0.0, 0.91), handlelength=1.2, labelspacing=0.16)

    # d: 85-Fold Held-Out Donor Pooled-Family Ville Audit (42,899 queries/budget, 0 false certs)
    panel_tag(fig, 0.518, 0.468, "d", "85-fold donor Ville audit (42,899 queries/budget)")
    axd = fig.add_axes([0.592, 0.080, 0.383, 0.340]); despine(axd)
    lcg = df_lodo_cert.groupby(["law", "m"], as_index=False).sum(numeric_only=True)
    lcg["all_pct"] = 100.0 * lcg["ville_cert_count"] / np.maximum(lcg["n_queries"], 1)
    lcg["rare_pct"] = 100.0 * lcg["ville_rare_cert_count"] / np.maximum(lcg["n_rare_queries"], 1)
    lcg["ag_pct"] = 100.0 * lcg["agree_count"] / np.maximum(lcg["n_queries"], 1)
    g0 = lcg[lcg["law"] == "successive_PPSWOR"].sort_values("m")
    axd.plot(g0["m"], g0["ag_pct"], color=NATURE_PAL["Uniform"], ls=":", lw=1.0, label="Empirical donor agreement")
    for lw_n, disp_n, clr_l, mk_l in [
        ("successive_PPSWOR", "Successive + DR", NATURE_PAL["RLS-DesRaj"], "D"),
        ("iid_HH", "i.i.d. + HH", NATURE_PAL["KernelHerding"], "o"),
    ]:
        g = lcg[lcg["law"] == lw_n].sort_values("m")
        axd.plot(g["m"], g["all_pct"], color=clr_l, lw=1.2, marker=mk_l, markersize=3.0, label=f"{disp_n} (all queries)")
        axd.plot(g["m"], g["rare_pct"], color=clr_l, lw=1.05, ls="--", marker=mk_l, markersize=2.8, markerfacecolor="#FFFFFF", label=f"{disp_n} (rare <2%)")
    set_log_budget_ticks(axd, sorted(lcg["m"].unique()), fontsize=6.3)
    axd.set_ylim(-4, 104)
    axd.set_xlabel("Training-donor label budget m", fontsize=6.9)
    axd.set_ylabel("Certified queries (%)", fontsize=6.9)
    axd.legend(frameon=False, fontsize=5.3, loc="center left", bbox_to_anchor=(0.01, 0.56), handlelength=1.3, labelspacing=0.18)

    save_nature_fig(fig, FIG_DIR / "fig9_nature_ville_certificates.pdf", PNG_DIR / "fig9_nature_ville_certificates.png")
    print("Built Figure 9 (fig9_nature_ville_certificates.pdf)")


if __name__ == "__main__":
    build_figure_3()
    build_figure_5()
    build_figure_6()
    build_figure_7()
    build_figure_8()
    build_figure_9()
