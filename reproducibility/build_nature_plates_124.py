#!/usr/bin/env python3
"""Build Nature Portfolio flagship plates 1, 2, and 4 at exact native 6.00-inch width:
  - Figure 1 (monograph/figures/fig1_nature_overview.pdf): Sketching Triple + Real Marrow/Lung Paradox + 9-Atlas Divergence
  - Figure 2 (monograph/figures/fig2_nature_sampling_mass.pdf): 50-PC Ridge-Leverage UMAPs + 3-Tissue Exact Draws/DR Mass + Parity
  - Figure 4 (monograph/figures/fig4_nature_clustering_anatomy.pdf): ComplexHeatmap Lineage x Cluster Matrices + 6-Seed Trajectories
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment

from nature_style import (
    NATURE_PAL, INK, AXIS_GRAY, MUTED_GRAY, BG_CELL_GRAY,
    apply_nature_rc, despine, panel_tag, set_log_budget_ticks,
    add_umap_corner_axes, dense_medoid, save_nature_fig,
)
from reduce_katana_results import load_all_results

ROOT = Path(__file__).resolve().parent
HERE = ROOT / "readability"
FIG_DIR = ROOT / "monograph" / "figures"
PNG_DIR = ROOT / "visual_options" / "nature_suite"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PNG_DIR.mkdir(parents=True, exist_ok=True)

umap_cache = np.load(HERE / "umap_bm_lung.npz")
bm_umap = umap_cache["bm_umap"]
lung_umap = umap_cache["lung_umap"]
seed0 = np.load(HERE / "seed0.npz")
df_part = pd.read_csv(HERE / "partitions.csv")
df_samp = pd.read_csv(HERE / "sampling.csv")

with np.load(ROOT / "v4_code_and_data/data/bm_bench_inputs.npz", allow_pickle=False) as z:
    X_bm = z["X"]
    bm_names, y_bm, bm_count = np.unique(z["labels"], return_counts=True, return_inverse=True)

with np.load(ROOT / "v4_code_and_data/data/lung_inputs.npz", allow_pickle=False) as z:
    X_lung = z["X"]
    lung_names, y_lung, lung_count = np.unique(z["labels"], return_counts=True, return_inverse=True)

with np.load(ROOT / "v4_code_and_data/data/thymus_inputs.npz", allow_pickle=False) as z:
    X_thy = z["X"]
    thy_names, y_thy, thy_count = np.unique(z["labels"], return_counts=True, return_inverse=True)

katana_data = load_all_results()
df_main = katana_data["main"]


def match_to_ref(pred: np.ndarray, ref_pred: np.ndarray, k_tot: int) -> np.ndarray:
    conf = np.bincount(k_tot * ref_pred + pred, minlength=k_tot * k_tot).reshape(k_tot, k_tot)
    _, col_ind = linear_sum_assignment(-conf)
    inv = np.empty(k_tot, dtype=int)
    inv[col_ind] = np.arange(k_tot)
    return inv[pred]


def compute_ridge_leverage_nq(X: np.ndarray) -> np.ndarray:
    """Exact median-spectrum ridge leverage n * q_i in 50-PC space (Definition 3.1)."""
    X64 = np.asarray(X, dtype=np.float64)
    _, s, _ = np.linalg.svd(X64, full_matrices=False)
    pos = s[s > 1e-12]
    lam = float(np.median(pos ** 2)) if len(pos) else 1.0
    # Thin SVD U: X = U diag(s) Vt => diag(X (X^T X + lam I)^{-1} X^T) = sum_j U_{ij}^2 s_j^2 / (s_j^2 + lam)
    U, s, _ = np.linalg.svd(X64, full_matrices=False)
    w_eig = (s ** 2) / (s ** 2 + lam)
    lev = (U ** 2) @ w_eig
    q = lev / np.sum(lev)
    return len(X64) * q


# ============================================================================
# FIGURE 1: Flagship Nature Opener (Page 3)
# ============================================================================
def build_figure_1():
    apply_nature_rc()
    fig = plt.figure(figsize=(6.0, 5.75), dpi=300)

    # --- ROW a: Compact Real-Manifold Sketching Triple (P, w, F_task) ---
    panel_tag(fig, 0.012, 0.985, "a", "The sketching triple (selection law P, reconstruction measure w, task contract) on Mouse bone marrow (n = 40,220)")

    rare_bm = bm_count[y_bm] < 0.02 * len(X_bm)
    ix_rls = seed0["bm_benchDRidx"]
    mass_dr = seed0["bm_benchDRmass"]
    lo, hi = bm_umap.min(0), bm_umap.max(0)
    sp = hi - lo
    xb = np.linspace(lo[0] - 0.07 * sp[0], hi[0] + 0.07 * sp[0], 84)
    yb = np.linspace(lo[1] - 0.07 * sp[1], hi[1] + 0.09 * sp[1], 84)
    y_top = hi[1] + 0.25 * sp[1]
    xc = 0.5 * (xb[:-1] + xb[1:])
    yc = 0.5 * (yb[:-1] + yb[1:])

    def kde_norm(pts, w=None):
        H, _, _ = np.histogram2d(pts[:, 0], pts[:, 1], bins=[xb, yb], weights=w)
        H = gaussian_filter(H.T, sigma=2.1)
        return H / max(H.max(), 1e-12)

    H_pop = kde_norm(bm_umap)
    H_raw = kde_norm(bm_umap[ix_rls])
    H_dr = kde_norm(bm_umap[ix_rls], w=mass_dr)

    # Stage 1: Full reference cohort
    ax1 = fig.add_axes([0.012, 0.735, 0.210, 0.210])
    ax1.set_xlim(xb[0], xb[-1]); ax1.set_ylim(yb[0], y_top)
    ax1.scatter(bm_umap[~rare_bm, 0], bm_umap[~rare_bm, 1], s=0.22, color="#DCE0E6", alpha=0.8, edgecolors="none", rasterized=True)
    ax1.scatter(bm_umap[rare_bm, 0], bm_umap[rare_bm, 1], s=0.38, color=NATURE_PAL["RLS-Raw"], alpha=0.65, edgecolors="none", rasterized=True)
    ax1.contour(xc, yc, H_pop, levels=[0.20, 0.52], colors=INK, linewidths=0.50)
    add_umap_corner_axes(ax1, "UMAP 1", "UMAP 2", frac=0.19)
    ax1.text(xb[0] + 0.3, y_top - 0.02 * sp[1], "1. Cohort X (5.1% rare)", fontsize=6.4, color=INK, va="top")

    # Stage 2: Ordered PPSWOR selection P
    ax2 = fig.add_axes([0.242, 0.735, 0.210, 0.210])
    ax2.set_xlim(xb[0], xb[-1]); ax2.set_ylim(yb[0], y_top); ax2.axis("off")
    ax2.scatter(bm_umap[:, 0], bm_umap[:, 1], s=0.20, color="#ECEEF2", alpha=0.75, edgecolors="none", rasterized=True)
    is_r = rare_bm[ix_rls]
    ax2.scatter(bm_umap[ix_rls[~is_r], 0], bm_umap[ix_rls[~is_r], 1], s=3.2, color=NATURE_PAL["RLS"], alpha=0.80, edgecolors="none")
    ax2.scatter(bm_umap[ix_rls[is_r], 0], bm_umap[ix_rls[is_r], 1], s=4.4, color=NATURE_PAL["RLS-Raw"], alpha=0.90, edgecolors="none")
    ax2.text(xb[0] + 0.3, y_top - 0.02 * sp[1], "2. Law P: RLS (m = 500)\n93 rare draws (3.6x share)", fontsize=6.2, color=INK, va="top")

    # Stage 3: Two measures on identical draw S (Equal 1/m contour shift vs Ordered DR bubble restoration)
    ax3 = fig.add_axes([0.472, 0.735, 0.215, 0.210])
    ax3.set_xlim(xb[0], xb[-1]); ax3.set_ylim(yb[0], y_top); ax3.axis("off")
    ax3.scatter(bm_umap[:, 0], bm_umap[:, 1], s=0.20, color="#ECEEF2", alpha=0.75, edgecolors="none", rasterized=True)
    ax3.scatter(bm_umap[ix_rls, 0], bm_umap[ix_rls, 1], s=5.0 * 500.0 * mass_dr * 0.55,
                c=np.where(is_r, NATURE_PAL["RLS-Raw"], NATURE_PAL["RLS-DesRaj"]),
                alpha=0.68, edgecolors=INK, linewidths=0.20)
    ax3.contour(xc, yc, H_dr, levels=[0.24, 0.58], colors=INK, linewidths=0.55)
    ax3.contour(xc, yc, H_raw, levels=[0.34], colors=NATURE_PAL["RLS-Raw"], linewidths=0.60, linestyles="--")
    ax3.text(xb[0] + 0.3, y_top - 0.02 * sp[1], "3. Measure w on same S\nSolid: DR | Dashed: 1/m", fontsize=6.2, color=INK, va="top")

    # Subtle hairline progression arrows between stages 1 -> 2 -> 3 -> 4
    for ax_x in [0.223, 0.453, 0.688]:
        fig.patches.append(mpl.patches.FancyArrowPatch(
            (ax_x, 0.832), (ax_x + 0.017, 0.832),
            transform=fig.transFigure, arrowstyle="-|>,head_width=2.2,head_length=3.2",
            lw=0.60, color=AXIS_GRAY
        ))

    # Stage 4: Task contracts summary (frameless hairline editorial block)
    ax4 = fig.add_axes([0.710, 0.738, 0.278, 0.205])
    ax4.set_xlim(0.0, 1.0)
    ax4.set_ylim(0.0, 1.0)
    ax4.axis("off")
    ax4.text(0.0, 0.97, "4. Task contracts", fontsize=6.5, color=INK, va="top")
    ax4.plot([0.0, 0.98], [0.85, 0.85], color=AXIS_GRAY, lw=0.45)
    rows_t = [
        ("Weighted k-means", "Sensitive to w; Ordered DR\nremoves linear target bias"),
        ("1-NN transfer", "Invariant to w > 0; governed\nby rare coverage & spillover"),
        ("Ridge Ville audit", "Sequential DR test certifies\nfull-atlas winner agreement"),
    ]
    for idx_r, (k_t, v_t) in enumerate(rows_t):
        yy = 0.78 - idx_r * 0.275
        ax4.text(0.0, yy, k_t, fontsize=6.0, color=NATURE_PAL["RLS-DesRaj"] if idx_r != 1 else NATURE_PAL["Coreset"], va="top")
        ax4.text(0.0, yy - 0.092, v_t, fontsize=5.5, color=AXIS_GRAY, va="top")

    # --- ROW b, c: Opposite Clustering Sign Across Real Tissues (Seed 0, dynamic ARI from partitions.csv) ---
    p_s0 = df_part[df_part["seed"] == 0].set_index(["dataset", "method"])["nn_ari"]
    bm_ari_u = float(p_s0.loc[("bm_bench", "Uniform")])
    bm_ari_r = float(p_s0.loc[("bm_bench", "Raw")])
    bm_ari_d = float(p_s0.loc[("bm_bench", "DR")])
    lu_ari_u = float(p_s0.loc[("lung", "Uniform")])
    lu_ari_r = float(p_s0.loc[("lung", "Raw")])
    lu_ari_d = float(p_s0.loc[("lung", "DR")])

    panel_tag(fig, 0.012, 0.706, "b", "Mouse bone marrow (G, GP, PE; m = 500)")
    panel_tag(fig, 0.512, 0.706, "c", "Human lung (Macrophage, AT2; m = 500)")

    bm_hues = ["#21578A", "#D56B27", "#2B7A5B", "#7A5195", "#A63A50", "#8C7A5B"]
    lu_hues = ["#245D7A", "#C86D2D", "#4A7C59", "#7B5C8E", "#A84A5C", "#8C7355"]

    def plot_focal_umap(rect, xy, y_true, pred_m, ref_dom, focal_cls, hues, ttl, show_l=False, tags=None):
        ax = fig.add_axes(rect)
        lo_u, hi_u = xy.min(0), xy.max(0)
        pad_u = 0.065 * (hi_u - lo_u)
        ax.set_xlim(lo_u[0] - pad_u[0], hi_u[0] + pad_u[0])
        ax.set_ylim(lo_u[1] - pad_u[1], hi_u[1] + pad_u[1])
        ax.set_aspect("equal", adjustable="box")
        bg = ~np.isin(y_true, focal_cls)
        ax.scatter(xy[bg, 0], xy[bg, 1], s=0.26, color=BG_CELL_GRAY, alpha=0.82, edgecolors="none", rasterized=True)
        foc_idx = np.where(~bg)[0]
        cl_col = {}
        for idx_h, cid in enumerate(ref_dom):
            if cid not in cl_col:
                cl_col[cid] = hues[idx_h % len(hues)]
        ex = len(ref_dom)
        for cid in np.unique(pred_m[foc_idx]):
            if cid not in cl_col:
                cl_col[cid] = hues[ex % len(hues)]
                ex += 1
        cols = np.array([cl_col[c] for c in pred_m[foc_idx]])
        ord_f = np.random.default_rng(901).permutation(len(foc_idx))
        ax.scatter(xy[foc_idx[ord_f], 0], xy[foc_idx[ord_f], 1], s=0.45, c=cols[ord_f], alpha=0.78, edgecolors="none", rasterized=True)
        if tags:
            for pts_t, lbl_t, off_t in tags:
                md = dense_medoid(pts_t)
                ax.annotate(lbl_t, xy=(md[0], md[1]), xytext=(md[0] + off_t[0], md[1] + off_t[1]),
                            fontsize=6.0, color=INK, ha="center", va="center",
                            arrowprops=dict(arrowstyle="-", lw=0.48, color=AXIS_GRAY, shrinkA=1, shrinkB=3))
        ax.set_title(ttl, fontsize=6.9, pad=2.0)
        if show_l:
            add_umap_corner_axes(ax, "UMAP 1", "UMAP 2", frac=0.18)
        else:
            ax.axis("off")
        return ax

    bm_top3 = np.argsort(-bm_count)[:3]
    k_bm = len(bm_count)
    bm_u_p = seed0["bm_benchUniformpred"]
    dom_bm = [int(np.bincount(bm_u_p[y_bm == c], minlength=k_bm).argmax()) for c in bm_top3]
    bm_r_p = match_to_ref(seed0["bm_benchRawpred"], bm_u_p, k_bm)
    bm_d_p = match_to_ref(seed0["bm_benchDRpred"], bm_u_p, k_bm)

    bm_tags = [
        (bm_umap[y_bm == int(np.where(bm_names == "granulocyte")[0][0])], "G", (3.6, -0.4)),
        (bm_umap[y_bm == int(np.where(bm_names == "granulocytopoietic cell")[0][0])], "GP", (3.8, 1.8)),
        (bm_umap[y_bm == int(np.where(bm_names == "proerythroblast")[0][0])], "PE", (4.0, -1.2)),
    ]
    plot_focal_umap([0.012, 0.390, 0.155, 0.240], bm_umap, y_bm, bm_u_p, dom_bm, bm_top3, bm_hues,
                    f"Uniform\n(ARI = {bm_ari_u:.3f})", show_l=True, tags=bm_tags)
    plot_focal_umap([0.172, 0.390, 0.155, 0.240], bm_umap, y_bm, bm_r_p, dom_bm, bm_top3, bm_hues,
                    f"RLS, equal wt.\n(ARI = {bm_ari_r:.3f})")
    plot_focal_umap([0.332, 0.390, 0.155, 0.240], bm_umap, y_bm, bm_d_p, dom_bm, bm_top3, bm_hues,
                    f"RLS + Ordered DR\n(ARI = {bm_ari_d:.3f})")

    lung_top2 = np.argsort(-lung_count)[:2]
    k_lu = len(lung_count)
    lu_r_p = seed0["lungRawpred"]
    dom_lu = [int(np.bincount(lu_r_p[y_lung == c], minlength=k_lu).argmax()) for c in lung_top2]
    lu_u_p = match_to_ref(seed0["lungUniformpred"], lu_r_p, k_lu)
    lu_d_p = match_to_ref(seed0["lungDRpred"], lu_r_p, k_lu)

    lu_tags = [
        (lung_umap[y_lung == int(np.where(lung_names == "macrophage")[0][0])], "Mφ", (-3.8, -4.4)),
        (lung_umap[y_lung == int(np.where(lung_names == "pulmonary alveolar type 2 cell")[0][0])], "AT2", (4.0, 3.2)),
    ]
    plot_focal_umap([0.512, 0.390, 0.155, 0.240], lung_umap, y_lung, lu_u_p, dom_lu, lung_top2, lu_hues,
                    f"Uniform\n(ARI = {lu_ari_u:.3f})", show_l=True, tags=lu_tags)
    plot_focal_umap([0.672, 0.390, 0.155, 0.240], lung_umap, y_lung, lu_r_p, dom_lu, lung_top2, lu_hues,
                    f"RLS, equal wt.\n(ARI = {lu_ari_r:.3f})")
    plot_focal_umap([0.832, 0.390, 0.155, 0.240], lung_umap, y_lung, lu_d_p, dom_lu, lung_top2, lu_hues,
                    f"RLS + Ordered DR\n(ARI = {lu_ari_d:.3f})")

    # --- ROW d, e: Nine-Atlas Clustering Sign vs Rare-Type (<2%) Transfer ---
    panel_tag(fig, 0.012, 0.352, "d", "Unsupervised clustering across 9 atlases")
    panel_tag(fig, 0.512, 0.352, "e", "Supervised rare-type (<2%) transfer across 9 atlases")

    ax_d = fig.add_axes([0.168, 0.080, 0.312, 0.235])
    despine(ax_d)
    lf_main = df_main[df_main["stratum"] == "label_free"].copy()
    ds_4b = lf_main[lf_main["m"].isin([250, 500, 1000, 2000])].groupby(["dataset", "method"], as_index=False)[["ari_unw_1nn", "ari_w_1nn"]].mean()
    ds_2b = lf_main[lf_main["m"].isin([250, 500])].groupby(["dataset", "method"], as_index=False)[["ari_unw_1nn", "ari_w_1nn"]].mean()
    u_4b = ds_4b[ds_4b["method"] == "Uniform"].set_index("dataset")["ari_unw_1nn"]
    u_2b = ds_2b[ds_2b["method"] == "Uniform"].set_index("dataset")["ari_unw_1nn"]

    arms_d = [
        ("RLS + Ordered DR", "RLS", "ari_w_1nn", False, NATURE_PAL["RLS-DesRaj"]),
        ("Coreset-FL + DR", "Coreset-FL", "ari_w_1nn", False, NATURE_PAL["Coreset-FL-DR"]),
        ("KernelHerding", "KernelHerding", "ari_unw_1nn", False, NATURE_PAL["KernelHerding"]),
        ("RLS, equal wt.", "RLS", "ari_unw_1nn", False, NATURE_PAL["RLS-Raw"]),
        ("Coreset, equal wt.", "Coreset", "ari_unw_1nn", False, NATURE_PAL["Coreset"]),
        ("GeoSketch", "GeoSketch", "ari_unw_1nn", False, NATURE_PAL["GeoSketch"]),
        ("Hopper†", "Hopper", "ari_unw_1nn", True, NATURE_PAL["Hopper"]),
    ]
    ax_d.axvline(0.0, color=AXIS_GRAY, lw=0.55, ls="--")
    for idx_y, (lbl_a, m_key, col_m, is_lim, col_pt) in enumerate(arms_d[::-1]):
        src = ds_2b if is_lim else ds_4b
        uref = u_2b if is_lim else u_4b
        sub = src[src["method"] == m_key].set_index("dataset")
        diffs = (sub[col_m] - uref.loc[sub.index]).values
        ax_d.scatter(diffs, np.full_like(diffs, idx_y), s=13, facecolors="none", edgecolors=col_pt, linewidths=0.78, zorder=3)
        ax_d.scatter([diffs.mean()], [idx_y], s=28, color=col_pt, zorder=4)
        if lbl_a == "RLS, equal wt.":
            bm_d = float(sub.loc["bone_marrow", col_m] - uref.loc["bone_marrow"])
            lu_d = float(sub.loc["lung", col_m] - uref.loc["lung"])
            ax_d.text(bm_d, idx_y + 0.30, "Marrow", fontsize=5.8, color=NATURE_PAL["RLS-Raw"], ha="center")
            ax_d.text(lu_d, idx_y + 0.30, "Lung", fontsize=5.8, color=NATURE_PAL["RLS-Raw"], ha="center")

    ax_d.set_yticks(range(len(arms_d)))
    ax_d.set_yticklabels([a[0] for a in arms_d[::-1]], fontsize=6.6)
    ax_d.set_xlabel("Propagated ARI difference vs. Uniform", fontsize=7.0)
    ax_d.set_xlim(-0.37, 0.23)
    ax_d.set_ylim(-0.6, len(arms_d) - 0.25)

    ax_e = fig.add_axes([0.585, 0.080, 0.395, 0.235])
    despine(ax_e)
    budgets_e = [250, 500, 1000, 2000, 4000, 8000]
    rare_9 = lf_main[lf_main["m"].isin(budgets_e)].groupby(["dataset", "method", "m"], as_index=False)["rare_f1_heldout_1nn"].mean().groupby(["method", "m"], as_index=False)["rare_f1_heldout_1nn"].mean()
    for m_key, lbl_e, col_l, ls_l, mk in [
        ("RLS", "RLS", NATURE_PAL["RLS"], "-", "s"),
        ("Coreset", "Coreset", NATURE_PAL["Coreset"], "--", "^"),
        ("Treehopper", "Treehopper", NATURE_PAL["Treehopper"], "-.", "D"),
        ("GeoSketch", "GeoSketch", NATURE_PAL["GeoSketch"], "-.", "v"),
        ("KernelHerding", "KernelHerding", NATURE_PAL["KernelHerding"], ":", "<"),
        ("Uniform", "Uniform", NATURE_PAL["Uniform"], ":", "o"),
    ]:
        g = rare_9[rare_9["method"] == m_key].sort_values("m")
        if m_key == "KernelHerding":
            g = g[g["m"] <= 4000]
        mfc = "#FFFFFF" if m_key == "Uniform" else col_l
        ax_e.plot(g["m"], g["rare_f1_heldout_1nn"], label=lbl_e, color=col_l, ls=ls_l, marker=mk,
                  markersize=3.2, markerfacecolor=mfc, markeredgewidth=0.75, lw=1.15)
    set_log_budget_ticks(ax_e, budgets_e, fontsize=6.5)
    ax_e.set_xlabel("Sketch budget m", fontsize=7.0)
    ax_e.set_ylabel("Rare-type (<2%) 1-NN Macro-F1", fontsize=7.0)
    ax_e.legend(frameon=False, fontsize=6.1, ncol=2, loc="lower right", handlelength=1.6, columnspacing=0.9)

    save_nature_fig(fig, FIG_DIR / "fig1_nature_overview.pdf", PNG_DIR / "fig1_nature_overview.png")
    print("Built Figure 1 (fig1_nature_overview.pdf)")


# ============================================================================
# FIGURE 2: Leverage Landscape, Three-Tissue Sketch Draws & Mass Calibration
# ============================================================================
def build_figure_2():
    apply_nature_rc()
    fig = plt.figure(figsize=(6.0, 6.20), dpi=300)

    # --- ROW a: Continuous 50-PC Ridge-Leverage Landscape (n * q_i) on Bone Marrow & Lung UMAPs ---
    panel_tag(fig, 0.012, 0.988, "a", "Per-cell 50-PC ridge-leverage landscape $nq_i$ ($1.0$ = uniform mass; log scale clipped to $[0.25, 32]$)")

    nq_bm = compute_ridge_leverage_nq(X_bm)
    nq_lu = compute_ridge_leverage_nq(X_lung)
    norm_lev = LogNorm(vmin=0.25, vmax=32.0)

    for j_u, (xy, nq, ttl_u, x_left, rare_names_call) in enumerate([
        (bm_umap, nq_bm, "Mouse bone marrow (n = 40,220)", 0.020, [("plasma cell", "Plasma (rare)", (3.8, 0.6)), ("granulocyte", "Granulocyte", (3.6, -0.5))]),
        (lung_umap, nq_lu, "Human lung (n = 65,844)", 0.470, [("macrophage", "Macrophage", (-3.8, -4.4)), ("pulmonary alveolar type 2 cell", "AT2", (-3.8, -1.6))]),
    ]):
        ax = fig.add_axes([x_left, 0.742, 0.390, 0.198])
        lo, hi = xy.min(0), xy.max(0); pad = 0.07 * (hi - lo)
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        ax.set_aspect("equal", adjustable="box")
        ord_l = np.argsort(nq)
        sc = ax.scatter(xy[ord_l, 0], xy[ord_l, 1], c=np.clip(nq[ord_l], 0.25, 32.0),
                        cmap="cividis", norm=norm_lev, s=0.32, alpha=0.85, edgecolors="none", rasterized=True)
        ax.set_title(ttl_u, fontsize=7.1, pad=2.5)
        if j_u == 0:
            add_umap_corner_axes(ax, "UMAP 1", "UMAP 2", frac=0.18)
            nms_arr, y_arr = bm_names, y_bm
        else:
            ax.axis("off")
            nms_arr, y_arr = lung_names, y_lung
        for c_nm, c_lbl, off_c in rare_names_call:
            matches = np.where(nms_arr == c_nm)[0]
            if len(matches):
                md = dense_medoid(xy[y_arr == int(matches[0])])
                ax.annotate(c_lbl, xy=(md[0], md[1]), xytext=(md[0] + off_c[0], md[1] + off_c[1]),
                            fontsize=5.8, color=INK, ha="center", va="center",
                            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.82),
                            arrowprops=dict(arrowstyle="-", lw=0.45, color=AXIS_GRAY, shrinkA=1, shrinkB=3))

    cax = fig.add_axes([0.900, 0.768, 0.015, 0.152])
    cb = fig.colorbar(sc, cax=cax, orientation="vertical", ticks=[0.25, 1.0, 4.0, 16.0, 32.0])
    cb.ax.set_yticklabels(["0.25×", "1×", "4×", "16×", "32×"], fontsize=5.9)
    cb.ax.tick_params(length=2.0, width=0.45, pad=1.5)
    cb.outline.set_linewidth(0.45)
    cb.set_label("Relative leverage $nq_i$", fontsize=6.3, labelpad=2.5)

    # --- BLOCK b: Three-Tissue Exact (PC1, PC2) Sketch Draws & Strict s = 5 * m * W_i^DR Mass ---
    panel_tag(fig, 0.012, 0.718, "b", "Selected cells and empirical mass in $(\\mathrm{PC}_1, \\mathrm{PC}_2)$ across three cohorts ($m = 500$, seed 0; orange: rare $<2\\%$)")

    col_headers = ["Uniform ($1/m$)", "GeoSketch ($1/m$)", "RLS, equal wt. ($1/m$)", "RLS + Ordered DR ($W_i^{\\mathrm{DR}}$)"]
    col_x = [0.132, 0.350, 0.568, 0.786]
    col_w = 0.196
    for j, ch in enumerate(col_headers):
        fig.text(col_x[j] + 0.5 * col_w, 0.678, ch, fontsize=6.7, ha="center", color=INK)

    tissues_b = [
        ("Mouse\nbone marrow\n(5.11% rare)", "bm_bench", X_bm, y_bm, bm_count),
        ("Human\nlung\n(13.45% rare)", "lung", X_lung, y_lung, lung_count),
        ("Human\nthymus\n(12.36% rare)", "thymus", X_thy, y_thy, thy_count),
    ]
    for r_i, (r_lbl, ds_k, X_mat, y_arr, cnt_arr) in enumerate(tissues_b):
        y0 = 0.530 - r_i * 0.144
        h_r = 0.126
        fig.text(0.012, y0 + 0.5 * h_r, r_lbl, fontsize=6.4, va="center", ha="left", color=INK)
        rare_mask = cnt_arr[y_arr] < 0.02 * len(X_mat)
        pc12 = X_mat[:, :2]
        lo_p, hi_p = pc12.min(0), pc12.max(0)
        pad_p = 0.06 * (hi_p - lo_p)
        sub_s = df_samp[df_samp["dataset"] == ds_k].set_index("method")

        arms_row = [
            ("Uniform", seed0[f"{ds_k}Uniformidx"], None),
            ("GeoSketch", seed0[f"{ds_k}GeoSketchidx"], None),
            ("Raw", seed0[f"{ds_k}Rawidx"], None),
            ("DR", seed0[f"{ds_k}DRidx"], seed0[f"{ds_k}DRmass"]),
        ]
        for j, (m_k, idx_s, w_dr) in enumerate(arms_row):
            ax = fig.add_axes([col_x[j], y0, col_w, h_r])
            despine(ax)
            ax.set_xlim(lo_p[0] - pad_p[0], hi_p[0] + pad_p[0])
            ax.set_ylim(lo_p[1] - pad_p[1], hi_p[1] + pad_p[1] + 0.22 * (hi_p[1] - lo_p[1]))
            ax.scatter(pc12[:, 0], pc12[:, 1], s=0.22, color=BG_CELL_GRAY, alpha=0.82, edgecolors="none", rasterized=True)

            # Fixed deterministic rendering key per cell (seed 901) without altering RLS order
            perm_draw = np.random.default_rng(901).permutation(len(idx_s))
            idx_ord = idx_s[perm_draw]
            is_r = rare_mask[idx_ord]
            cols_pts = np.where(is_r, NATURE_PAL["RLS-Raw"], NATURE_PAL["RLS"] if m_k != "DR" else NATURE_PAL["RLS-DesRaj"])
            if w_dr is None:
                # Strict equal area s = 5.0 pt^2
                ax.scatter(pc12[idx_ord, 0], pc12[idx_ord, 1], s=5.0, c=cols_pts, alpha=0.80, edgecolors="none")
                rc = int(sub_s.loc[m_k, "rare_cells"])
                cov = int(sub_s.loc[m_k, "covered"])
                rtot = int(sub_s.loc[m_k, "rare_types"])
                badge = f"{rc} rare ({cov}/{rtot} types)"
            else:
                # Strict unclipped area s = 5 * m * W_i^DR (m = 500)
                w_ord = w_dr[perm_draw]
                ax.scatter(pc12[idx_ord, 0], pc12[idx_ord, 1], s=5.0 * 500.0 * w_ord, c=cols_pts, alpha=0.68, edgecolors="none")
                rm = float(sub_s.loc["DR", "rare_mass"])
                tm = float(sub_s.loc["DR", "total"])
                badge = f"rare W = {rm:.3f} (sum = {tm:.2f})"
            ax.text(0.03, 0.96, badge, transform=ax.transAxes, fontsize=5.7, color=INK, va="top", ha="left")
            ax.set_xticks([]); ax.set_yticks([])
            if r_i == 2 and j == 0:
                ax.set_xlabel("PC 1", fontsize=6.3, labelpad=1.5)
                ax.set_ylabel("PC 2", fontsize=6.3, labelpad=1.5)

    # --- BOTTOM ROW c, d: Rare Type Coverage vs Rare Mass Parity ---
    panel_tag(fig, 0.012, 0.215, "c", "Rare (<2%) cell draws & type coverage (m = 500)")
    panel_tag(fig, 0.512, 0.215, "d", "Rare (<2%) mass calibration vs. population share")

    ax_c = fig.add_axes([0.095, 0.055, 0.370, 0.130])
    despine(ax_c)
    ds_keys = ["bm_bench", "thymus", "lung"]
    ds_short = ["Marrow\n(6 rare)", "Thymus\n(19 rare)", "Lung\n(20 rare)"]
    x_c = np.arange(len(ds_keys))
    for off_x, m_k, lbl_c, col_c, mk_c in [
        (-0.18, "Uniform", "Uniform", NATURE_PAL["Uniform"], "o"),
        (0.0, "GeoSketch", "GeoSketch", NATURE_PAL["GeoSketch"], "s"),
        (0.18, "Raw", "RLS / RLS+DR", NATURE_PAL["RLS-DesRaj"], "D"),
    ]:
        vals_cov = [100.0 * float(df_samp[(df_samp["dataset"] == d) & (df_samp["method"] == m_k)]["covered"].iloc[0]) /
                    float(df_samp[(df_samp["dataset"] == d) & (df_samp["method"] == m_k)]["rare_types"].iloc[0]) for d in ds_keys]
        for xi, vc in zip(x_c + off_x, vals_cov):
            ax_c.plot([xi, xi], [0, vc], color=col_c, lw=1.0, alpha=0.75)
        mfc = "#FFFFFF" if m_k == "Uniform" else col_c
        ax_c.scatter(x_c + off_x, vals_cov, marker=mk_c, s=22, facecolor=mfc, edgecolor=col_c, linewidths=0.8, label=lbl_c, zorder=4)
    ax_c.set_xticks(x_c); ax_c.set_xticklabels(ds_short, fontsize=6.3)
    ax_c.set_ylabel("Rare types hit (%)", fontsize=6.8)
    ax_c.set_xlim(-0.42, 2.42); ax_c.set_ylim(38, 118)
    ax_c.legend(frameon=False, fontsize=5.6, loc="upper left", ncol=3, handlelength=0.8, columnspacing=0.6)

    ax_d = fig.add_axes([0.585, 0.055, 0.390, 0.130])
    despine(ax_d)
    true_pct = {
        "bm_bench": 100.0 * (bm_count[y_bm] < 0.02 * len(X_bm)).mean(),
        "thymus": 100.0 * (thy_count[y_thy] < 0.02 * len(X_thy)).mean(),
        "lung": 100.0 * (lung_count[y_lung] < 0.02 * len(X_lung)).mean(),
    }
    ax_d.plot([0, 18], [0, 18], color=AXIS_GRAY, lw=0.60, ls="--")
    for m_k, lbl_m, mk_m, col_m, norm_flag in [
        ("GeoSketch", "GeoSketch ($1/m$)", "s", NATURE_PAL["GeoSketch"], False),
        ("Raw", "RLS ($1/m$)", "^", NATURE_PAL["RLS-Raw"], False),
        ("Uniform", "Uniform ($1/m$)", "o", NATURE_PAL["Uniform"], False),
        ("DR", "DR sum ($100\\sum W_{\\mathrm{rare}}$)", "o", NATURE_PAL["RLS-DesRaj"], False),
        ("DR", "DR share ($W_{\\mathrm{rare}}/W_{\\mathrm{tot}}$)", "D", NATURE_PAL["OrderedDR"], True),
    ]:
        xs_p, ys_p = [], []
        for d in ds_keys:
            rw = df_samp[(df_samp["dataset"] == d) & (df_samp["method"] == m_k)].iloc[0]
            xs_p.append(true_pct[d])
            ys_p.append(100.0 * (rw["rare_mass"] / rw["total"] if norm_flag else rw["rare_mass"]))
        mfc = "#FFFFFF" if (m_k == "Uniform" or norm_flag) else col_m
        ax_d.scatter(xs_p, ys_p, label=lbl_m, marker=mk_m, s=20, facecolor=mfc, edgecolor=col_m, linewidths=0.78, zorder=4)
    ax_d.set_xlim(3.5, 15.5); ax_d.set_ylim(0, 72)
    ax_d.set_xlabel("Population rare share (%)", fontsize=6.8)
    ax_d.set_ylabel("Sketch rare mass (%)", fontsize=6.8)
    ax_d.legend(frameon=False, fontsize=5.3, loc="upper left", ncol=2, handlelength=0.8, columnspacing=0.5, labelspacing=0.18)

    save_nature_fig(fig, FIG_DIR / "fig2_nature_sampling_mass.pdf", PNG_DIR / "fig2_nature_sampling_mass.png")
    print("Built Figure 2 (fig2_nature_sampling_mass.pdf)")


# ============================================================================
# FIGURE 4: Real Single-Cell Clustering Anatomy (ComplexHeatmap + 6-Seed Paired)
# ============================================================================
def build_figure_4():
    apply_nature_rc()
    fig = plt.figure(figsize=(6.0, 5.50), dpi=300)
    cmap_blues = LinearSegmentedColormap.from_list("nature_blues", ["#FFFFFF", "#DCE8F4", "#7AAAD0", "#134B8A"])

    def compute_unified_matrices(y_true, k_tot, row_class_ids, preds_dict):
        """Unified deterministic matching rule across tissues:
        Align every method's clusters one-to-one to Uniform via Hungarian overlap on all n cells;
        select the dominant Uniform cluster of each displayed row + largest secondary split clusters up to 6 cols,
        plus 'Oth.' summing all remaining clusters so every row sums strictly to 100.0%.
        """
        ref_p = preds_dict["Uniform"]
        chosen_cols = []
        for rc in row_class_ids:
            bc = np.bincount(ref_p[y_true == rc], minlength=k_tot)
            c_dom = int(bc.argmax())
            if c_dom not in chosen_cols:
                chosen_cols.append(c_dom)
        foc_mask = np.isin(y_true, row_class_ids)
        rem_counts = np.bincount(ref_p[foc_mask], minlength=k_tot)
        for c_ex in np.argsort(-rem_counts):
            if int(c_ex) not in chosen_cols and len(chosen_cols) < 6:
                chosen_cols.append(int(c_ex))

        mats = {}
        for m_name, p_raw in preds_dict.items():
            p_al = ref_p if m_name == "Uniform" else match_to_ref(p_raw, ref_p, k_tot)
            M = np.zeros((len(row_class_ids), len(chosen_cols) + 1))
            for r_i, rc in enumerate(row_class_ids):
                sub_p = p_al[y_true == rc]
                bc = np.bincount(sub_p, minlength=k_tot) / max(len(sub_p), 1)
                for c_j, col_id in enumerate(chosen_cols):
                    M[r_i, c_j] = 100.0 * bc[col_id]
                M[r_i, -1] = max(0.0, 100.0 - M[r_i, :-1].sum())
            mats[m_name] = M
        col_labels = [f"C{j+1}" for j in range(len(chosen_cols))] + ["Oth."]
        return mats, col_labels

    # --- ROW 1: Mouse Bone Marrow ---
    panel_tag(fig, 0.012, 0.985, "a", "Mouse bone marrow")
    panel_tag(fig, 0.272, 0.985, "b", "Row-normalized lineage membership (%; m = 500)")

    bm_rows_spec = [
        ("granulocyte", "Granulocyte (G)", "#21578A", "G", (3.6, -0.4)),
        ("granulocytopoietic cell", "Granulocytopoietic (GP)", "#D56B27", "GP", (3.8, 1.8)),
        ("proerythroblast", "Proerythroblast (PE)", "#2B7A5B", "PE", (4.0, -1.2)),
        ("promonocyte", "Promonocyte", "#7A5195", "PM", None),
        ("monocyte", "Monocyte", "#8C6D46", "Mo", None),
        ("erythroblast", "Erythroblast", "#A63A50", "Eb", None),
    ]
    bm_row_ids = [int(np.where(bm_names == s[0])[0][0]) for s in bm_rows_spec]

    ax_a = fig.add_axes([0.012, 0.680, 0.225, 0.265])
    lo, hi = bm_umap.min(0), bm_umap.max(0); pad = 0.065 * (hi - lo)
    ax_a.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); ax_a.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    ax_a.set_aspect("equal", adjustable="datalim")
    bg_bm = ~np.isin(y_bm, bm_row_ids)
    ax_a.scatter(bm_umap[bg_bm, 0], bm_umap[bg_bm, 1], s=0.24, color=BG_CELL_GRAY, alpha=0.82, edgecolors="none", rasterized=True)
    for cid, _, col_h, short_t, off_t in zip(bm_row_ids, [s[1] for s in bm_rows_spec], [s[2] for s in bm_rows_spec], [s[3] for s in bm_rows_spec], [s[4] for s in bm_rows_spec]):
        pts = bm_umap[y_bm == cid]
        ax_a.scatter(pts[:, 0], pts[:, 1], s=0.38, color=col_h, alpha=0.76, edgecolors="none", rasterized=True)
        if off_t is not None:
            md = dense_medoid(pts)
            ax_a.annotate(short_t, xy=(md[0], md[1]), xytext=(md[0] + off_t[0], md[1] + off_t[1]),
                          fontsize=6.0, color=INK, ha="center", va="center",
                          arrowprops=dict(arrowstyle="-", lw=0.48, color=AXIS_GRAY, shrinkA=1, shrinkB=3))
    add_umap_corner_axes(ax_a, "UMAP 1", "UMAP 2", frac=0.18)

    bm_preds = {"Uniform": seed0["bm_benchUniformpred"], "RLS, equal wt.": seed0["bm_benchRawpred"], "RLS + Ordered DR": seed0["bm_benchDRpred"]}
    bm_mats, bm_cols = compute_unified_matrices(y_bm, len(bm_count), bm_row_ids, bm_preds)

    def draw_heatmap_triplet(y0, h, row_labels, mats_dict, col_labels, show_cbar=False):
        m_order = ["Uniform", "RLS, equal wt.", "RLS + Ordered DR"]
        im_last = None
        for j, m_ttl in enumerate(m_order):
            ax = fig.add_axes([0.395 + j * 0.198, y0, 0.184, h])
            M = mats_dict[m_ttl]
            im_last = ax.imshow(M, cmap=cmap_blues, vmin=0.0, vmax=100.0, aspect="auto")
            ax.set_xticks(np.arange(M.shape[1]))
            ax.set_xticklabels(col_labels, fontsize=6.0, rotation=45, ha="right")
            ax.set_yticks(np.arange(M.shape[0]))
            ax.set_yticklabels(row_labels if j == 0 else [], fontsize=6.5)
            ax.set_xticks(np.arange(-0.5, M.shape[1], 1), minor=True)
            ax.set_yticks(np.arange(-0.5, M.shape[0], 1), minor=True)
            ax.grid(which="minor", color="#D4D8E0", linestyle="-", linewidth=0.45)
            ax.tick_params(which="minor", bottom=False, left=False)
            ax.tick_params(which="major", length=1.8, width=0.5, pad=1.5)
            for sp in ax.spines.values():
                sp.set_edgecolor(AXIS_GRAY)
                sp.set_linewidth(0.55)
            for r_i in range(M.shape[0]):
                for c_i in range(M.shape[1]):
                    val = M[r_i, c_i]
                    if val >= 18.0:
                        txt_c = "#FFFFFF" if val >= 50.0 else INK
                        ax.text(c_i, r_i, f"{int(round(val))}", fontsize=5.6, color=txt_c, ha="center", va="center")
            ax.set_title(m_ttl, fontsize=7.1, pad=2.8)
        if show_cbar and im_last is not None:
            fig.text(0.880, 0.976, "Row share (%)", fontsize=6.0, ha="right", va="center", color=AXIS_GRAY)
            cax = fig.add_axes([0.888, 0.970, 0.082, 0.011])
            cb = fig.colorbar(im_last, cax=cax, orientation="horizontal", ticks=[0, 50, 100])
            cb.ax.tick_params(labelsize=5.7, length=1.5, width=0.45, pad=1.0)
            cb.outline.set_linewidth(0.45)

    draw_heatmap_triplet(0.695, 0.225, [s[1] for s in bm_rows_spec], bm_mats, bm_cols, show_cbar=True)

    # --- ROW 2: Human Lung ---
    panel_tag(fig, 0.012, 0.626, "c", "Human lung")
    panel_tag(fig, 0.272, 0.626, "d", "Row-normalized compartment membership across matched clusters (%; m = 500)")

    lu_rows_spec = [
        ("macrophage", "Macrophage (Mφ)", "#245D7A", "Mφ", (-3.8, -4.4)),
        ("pulmonary alveolar type 2 cell", "Alveolar type 2 (AT2)", "#C86D2D", "AT2", (4.0, 3.2)),
        ("capillary endothelial cell", "Capillary endo.", "#4A7C59", "Cap", None),
        ("basal cell", "Basal cell", "#7B5C8E", "Bas", None),
        ("pulmonary alveolar type 1 cell", "Alveolar type 1", "#8C7355", "AT1", None),
    ]
    lu_row_ids = [int(np.where(lung_names == s[0])[0][0]) for s in lu_rows_spec]

    ax_c = fig.add_axes([0.012, 0.350, 0.225, 0.248])
    lo_l, hi_l = lung_umap.min(0), lung_umap.max(0); pad_l = 0.065 * (hi_l - lo_l)
    ax_c.set_xlim(lo_l[0] - pad_l[0], hi_l[0] + pad_l[0]); ax_c.set_ylim(lo_l[1] - pad_l[1], hi_l[1] + pad_l[1])
    ax_c.set_aspect("equal", adjustable="datalim")
    bg_lu = ~np.isin(y_lung, lu_row_ids)
    ax_c.scatter(lung_umap[bg_lu, 0], lung_umap[bg_lu, 1], s=0.22, color=BG_CELL_GRAY, alpha=0.82, edgecolors="none", rasterized=True)
    for cid, _, col_h, short_t, off_t in zip(lu_row_ids, [s[1] for s in lu_rows_spec], [s[2] for s in lu_rows_spec], [s[3] for s in lu_rows_spec], [s[4] for s in lu_rows_spec]):
        pts = lung_umap[y_lung == cid]
        ax_c.scatter(pts[:, 0], pts[:, 1], s=0.35, color=col_h, alpha=0.76, edgecolors="none", rasterized=True)
        if off_t is not None:
            md = dense_medoid(pts)
            ax_c.annotate(short_t, xy=(md[0], md[1]), xytext=(md[0] + off_t[0], md[1] + off_t[1]),
                          fontsize=6.0, color=INK, ha="center", va="center",
                          arrowprops=dict(arrowstyle="-", lw=0.48, color=AXIS_GRAY, shrinkA=1, shrinkB=3))
    add_umap_corner_axes(ax_c, "UMAP 1", "UMAP 2", frac=0.18)

    lu_preds = {"Uniform": seed0["lungUniformpred"], "RLS, equal wt.": seed0["lungRawpred"], "RLS + Ordered DR": seed0["lungDRpred"]}
    lu_mats, lu_cols = compute_unified_matrices(y_lung, len(lung_count), lu_row_ids, lu_preds)
    draw_heatmap_triplet(0.370, 0.205, [s[1] for s in lu_rows_spec], lu_mats, lu_cols, show_cbar=False)

    # --- ROW 3: Six-Seed Paired Trajectories (seeds 0..5, m = 500, shared 6 starts) ---
    xs = np.array([0, 1, 2])
    x_starts = [0.070, 0.314, 0.560, 0.808]
    cols_arm = [NATURE_PAL["Uniform"], NATURE_PAL["RLS-Raw"], NATURE_PAL["RLS-DesRaj"]]

    # e: Marrow ARI
    panel_tag(fig, 0.012, 0.280, "e", "Marrow ARI (6 seeds)")
    axe = fig.add_axes([x_starts[0], 0.065, 0.168, 0.175]); despine(axe)
    piv_e = df_part[df_part["dataset"] == "bm_bench"].pivot(index="seed", columns="method", values="nn_ari")[["Uniform", "Raw", "DR"]]
    for s_i in piv_e.index:
        axe.plot(xs, piv_e.loc[s_i].values, color="#B8BFC7", lw=0.70, zorder=2)
        axe.scatter(xs, piv_e.loc[s_i].values, s=11, facecolor="#FFFFFF", edgecolor="#7E8690", linewidths=0.62, zorder=3)
    me = piv_e.mean(0).values
    axe.plot(xs, me, color=INK, lw=1.1, zorder=4)
    for xi, mv, cm in zip(xs, me, cols_arm):
        axe.scatter([xi], [mv], s=25, color=cm, zorder=5)
    axe.set_xticks(xs); axe.set_xticklabels(["Unif.", "RLS", "DR"], fontsize=6.5)
    axe.set_ylabel("Propagated ARI", fontsize=6.8, labelpad=2.0)
    axe.set_xlim(-0.35, 2.35); axe.set_ylim(0.27, 0.60)

    # f: Marrow G/GP/PE & G/GP Coalescence (explicitly distinguished)
    panel_tag(fig, 0.258, 0.280, "f", "Marrow coalescence")
    axf = fig.add_axes([x_starts[1], 0.065, 0.168, 0.175]); despine(axf)
    piv_co3 = df_part[df_part["dataset"] == "bm_bench"].pivot(index="seed", columns="method", values="nn_co3")[["Uniform", "Raw", "DR"]]
    piv_co12 = df_part[df_part["dataset"] == "bm_bench"].pivot(index="seed", columns="method", values="nn_co12")[["Uniform", "Raw", "DR"]]
    for s_i in piv_co3.index:
        axf.plot(xs, piv_co3.loc[s_i].values, color="#B8BFC7", lw=0.68, zorder=2)
    axf.plot(xs, piv_co3.mean(0).values, color=INK, lw=1.1, label="G/GP/PE", zorder=4)
    axf.plot(xs, piv_co12.mean(0).values, color=NATURE_PAL["GeoSketch"], lw=1.0, ls="--", label="G/GP", zorder=4)
    for xi, mv, cm in zip(xs, piv_co3.mean(0).values, cols_arm):
        axf.scatter([xi], [mv], s=24, color=cm, zorder=5)
    axf.set_xticks(xs); axf.set_xticklabels(["Unif.", "RLS", "DR"], fontsize=6.5)
    axf.set_ylabel("Coalescence", fontsize=6.8, labelpad=2.0)
    axf.set_xlim(-0.35, 2.35); axf.set_ylim(-0.03, 0.54)
    axf.legend(frameon=False, fontsize=5.7, loc="upper right", handlelength=1.2)

    # g: Lung ARI
    panel_tag(fig, 0.504, 0.280, "g", "Lung ARI (6 seeds)")
    axg = fig.add_axes([x_starts[2], 0.065, 0.168, 0.175]); despine(axg)
    piv_g = df_part[df_part["dataset"] == "lung"].pivot(index="seed", columns="method", values="nn_ari")[["Uniform", "Raw", "DR"]]
    for s_i in piv_g.index:
        axg.plot(xs, piv_g.loc[s_i].values, color="#B8BFC7", lw=0.70, zorder=2)
        axg.scatter(xs, piv_g.loc[s_i].values, s=11, facecolor="#FFFFFF", edgecolor="#7E8690", linewidths=0.62, zorder=3)
    mg = piv_g.mean(0).values
    axg.plot(xs, mg, color=INK, lw=1.1, zorder=4)
    for xi, mv, cm in zip(xs, mg, cols_arm):
        axg.scatter([xi], [mv], s=25, color=cm, zorder=5)
    axg.set_xticks(xs); axg.set_xticklabels(["Unif.", "RLS", "DR"], fontsize=6.5)
    axg.set_ylabel("Propagated ARI", fontsize=6.8, labelpad=2.0)
    axg.set_xlim(-0.35, 2.35); axg.set_ylim(0.48, 0.82)

    # h: Lung Macrophage & AT2 inverse-Simpson effective clusters (separated)
    panel_tag(fig, 0.752, 0.280, "h", "Lung effective splits")
    axh = fig.add_axes([x_starts[3], 0.065, 0.168, 0.175]); despine(axh)
    piv_sp1 = df_part[df_part["dataset"] == "lung"].pivot(index="seed", columns="method", values="nn_split1")[["Uniform", "Raw", "DR"]]
    piv_sp2 = df_part[df_part["dataset"] == "lung"].pivot(index="seed", columns="method", values="nn_split2")[["Uniform", "Raw", "DR"]]
    axh.plot(xs, piv_sp1.mean(0).values, color=NATURE_PAL["RLS-DesRaj"], lw=1.1, marker="o", markersize=3.5, label="Mφ")
    axh.plot(xs, piv_sp2.mean(0).values, color=NATURE_PAL["GeoSketch"], lw=1.1, ls="--", marker="s", markersize=3.3, label="AT2")
    for s_i in piv_sp1.index:
        axh.plot(xs, piv_sp1.loc[s_i].values, color=NATURE_PAL["RLS-DesRaj"], lw=0.45, alpha=0.28)
        axh.plot(xs, piv_sp2.loc[s_i].values, color=NATURE_PAL["GeoSketch"], lw=0.45, ls="--", alpha=0.28)
    axh.set_xticks(xs); axh.set_xticklabels(["Unif.", "RLS", "DR"], fontsize=6.5)
    axh.set_ylabel("Inv.-Simpson clusters", fontsize=6.7, labelpad=2.0)
    axh.set_xlim(-0.35, 2.35); axh.set_ylim(0.95, 3.35)
    axh.legend(frameon=False, fontsize=5.7, loc="upper center", ncol=2, handlelength=1.1, columnspacing=0.6)

    save_nature_fig(fig, FIG_DIR / "fig4_nature_clustering_anatomy.pdf", PNG_DIR / "fig4_nature_clustering_anatomy.png")
    print("Built Figure 4 (fig4_nature_clustering_anatomy.pdf)")


if __name__ == "__main__":
    build_figure_1()
    build_figure_2()
    build_figure_4()
