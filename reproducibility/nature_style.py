#!/usr/bin/env python3
"""Shared Nature Portfolio (Nature / Nature Methods / Nature Biotechnology) visual system.
Native 6.00-inch width (152.4 mm = 432.0 PDF pt, matching monograph/impeccable_arxiv.sty 1:1).
"""
from __future__ import annotations
import math
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

# Colorblind-safe Okabe-Ito / NPG mechanism-family palette shared across Figures 1-9
NATURE_PAL = {
    "Uniform": "#595959",          # Neutral charcoal baseline (open white-center circle)
    "RLS": "#1B4F8C",              # Deep sapphire (RandNLA leverage)
    "RLS-Raw": "#D55E00",          # Okabe-Ito vermilion (unweighted leverage tilt)
    "RLS-DesRaj": "#0072B2",       # Okabe-Ito ocean blue / NPG cobalt (Ordered Des Raj)
    "OrderedDR": "#009E73",        # Okabe-Ito emerald-teal (Ordered Des Raj repair accent)
    "Coreset": "#00856F",          # Deep NPG teal (guarded pilot sensitivity)
    "Coreset-FL": "#CC79A7",       # Okabe-Ito muted rose-magenta (capped sensitivity)
    "Coreset-FL-DR": "#2B8CBE",    # Cerulean DR
    "SeuratV5-Lev": "#3B8BC2",     # Sky-sapphire (approximate leverage)
    "KernelHerding": "#6A51A3",    # Muted royal purple (MMD herding)
    "GeoSketch": "#B86B23",        # Warm ochre-bronze (plaid covering)
    "RP+FPS": "#E69F00",           # Okabe-Ito amber (random-projection FPS)
    "Treehopper": "#8C4A7E",       # Muted plum (partitioned k-center)
    "Hopper": "#A8558F",           # Orchid-plum (greedy k-center)
    "scSampler-B1": "#7B68A6",     # Slate-violet
    "scSampler-B16": "#927FB8",    # Lavender-slate
    "scValue": "#8C1D2E",          # Bordeaux star (source-label-aware oracle)
}

INK = "#18181B"
AXIS_GRAY = "#27272A"
MUTED_GRAY = "#71717A"
BG_CELL_GRAY = "#E6E8EC"
REF_LINE_GRAY = "#52525B"


def apply_nature_rc():
    """Configure Matplotlib to strict Nature Portfolio vector & Helvetica Neue specifications."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Helvetica Neue",
        "mathtext.it": "Helvetica Neue:italic",
        "mathtext.bf": "Helvetica Neue:bold",
        "font.size": 7.3,
        "axes.titlesize": 7.6,
        "axes.titleweight": "normal",
        "axes.labelsize": 7.3,
        "axes.labelweight": "normal",
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.9,
        "legend.fontsize": 6.5,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": AXIS_GRAY,
        "ytick.color": AXIS_GRAY,
        "axes.edgecolor": AXIS_GRAY,
        "axes.linewidth": 0.55,
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def despine(ax, trim_bottom=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.55)
    ax.spines["bottom"].set_linewidth(0.55)
    if trim_bottom:
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", length=0)
    ax.tick_params(direction="out", length=2.5, width=0.55, pad=2.0)


def panel_tag(fig, x: float, y: float, letter: str, subtitle: str = ""):
    """Place Nature-standard lowercase bold panel identifier + regular charcoal subtitle."""
    fig.text(x, y, letter, fontsize=9.2, fontweight="bold", color=INK, ha="left", va="top")
    if subtitle:
        fig.text(x + 0.021, y - 0.001, subtitle, fontsize=7.5, fontweight="normal", color=INK, ha="left", va="top")


def set_log_budget_ticks(ax, budgets, fontsize=6.7):
    ax.set_xscale("log")
    ax.set_xticks(budgets)
    lbls = []
    for b in budgets:
        b_i = int(b)
        if b_i >= 10000:
            lbls.append(f"{b_i // 1000}k")
        elif b_i >= 1000:
            lbls.append(f"{b_i:,}")
        else:
            lbls.append(str(b_i))
    ax.set_xticklabels(lbls, fontsize=fontsize)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.minorticks_off()


def add_umap_corner_axes(ax, xlabel="UMAP 1", ylabel="UMAP 2", frac=0.17):
    """Understated Scanpy/Seurat bottom-left L-arrow in 0.55 pt charcoal."""
    ax.axis("off")
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    dx = (x1 - x0) * frac
    dy = (y1 - y0) * frac
    ox = x0 + (x1 - x0) * 0.072
    oy = y0 + (y1 - y0) * 0.050
    kw = dict(arrowstyle="-|>,head_width=0.14,head_length=0.24", lw=0.58, color=AXIS_GRAY, shrinkA=0, shrinkB=0)
    ax.annotate("", xy=(ox + dx, oy), xytext=(ox, oy), arrowprops=kw)
    ax.annotate("", xy=(ox, oy + dy), xytext=(ox, oy), arrowprops=kw)
    ax.text(ox + dx * 0.52, oy - dy * 0.24, xlabel, fontsize=5.9, color=AXIS_GRAY, ha="center", va="top")
    ax.text(ox - dx * 0.18, oy + dy * 0.52, ylabel, fontsize=5.9, color=AXIS_GRAY, ha="right", va="center", rotation=90)


def dense_medoid(pts: np.ndarray, bins: int = 36) -> np.ndarray:
    """Return actual point in pts nearest the highest-density 2D histogram peak."""
    if len(pts) == 0:
        return np.zeros(2)
    if len(pts) < 10:
        return np.median(pts, axis=0)
    H, xe, ye = np.histogram2d(pts[:, 0], pts[:, 1], bins=bins)
    ix, iy = np.unravel_index(np.argmax(H), H.shape)
    mask = (
        (pts[:, 0] >= xe[ix]) & (pts[:, 0] <= xe[ix + 1]) &
        (pts[:, 1] >= ye[iy]) & (pts[:, 1] <= ye[iy + 1])
    )
    sub = pts[mask] if np.any(mask) else pts
    ctr = sub.mean(axis=0)
    return sub[np.argmin(np.sum((sub - ctr) ** 2, axis=1))]


def place_non_overlapping_labels(ax, xs, ys, labels, colors=None, x_log=False, fontsize=6.4, pad_frac=(0.18, 0.28, 0.14, 0.16)):
    """Collision-minimizing regular-weight scatter labeler with hairline leader segments."""
    if len(xs) == 0:
        return
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    n_pts = len(xs)
    if colors is None:
        colors = [INK] * n_pts

    lx = np.log10(np.maximum(xs, 1e-8)) if x_log else xs.copy()
    xmin, xmax = float(np.nanmin(lx)), float(np.nanmax(lx))
    ymin, ymax = float(np.nanmin(ys)), float(np.nanmax(ys))
    xr = max(xmax - xmin, 1e-6)
    yr = max(ymax - ymin, 1e-6)

    x_lo, x_hi = xmin - pad_frac[0] * xr, xmax + pad_frac[1] * xr
    y_lo, y_hi = ymin - pad_frac[2] * yr, ymax + pad_frac[3] * yr
    if x_log:
        ax.set_xlim(10 ** x_lo, 10 ** x_hi)
    else:
        ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)

    span_x = x_hi - x_lo
    span_y = y_hi - y_lo
    nx = (lx - x_lo) / span_x
    ny = (ys - y_lo) / span_y

    cands = [
        (0.022, 0.000, "left"),
        (-0.022, 0.000, "right"),
        (0.022, 0.048, "left"),
        (0.022, -0.048, "left"),
        (-0.022, 0.048, "right"),
        (-0.022, -0.048, "right"),
        (0.018, 0.092, "left"),
        (0.018, -0.092, "left"),
        (-0.018, 0.092, "right"),
        (-0.018, -0.092, "right"),
        (0.014, 0.138, "left"),
        (0.014, -0.138, "left"),
        (-0.014, 0.138, "right"),
        (-0.014, -0.138, "right"),
        (0.026, 0.182, "left"),
        (-0.026, -0.182, "right"),
    ]

    crowd = [-float(np.sum(np.exp(-((nx - nx[i]) ** 2 + (ny - ny[i]) ** 2) / 0.015))) for i in range(n_pts)]
    order = np.argsort(crowd)
    dot_rx, dot_ry = 0.020, 0.030
    placed_boxes = []

    def box_ov(a, b):
        return max(0.0, min(a[1], b[1]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[2], b[2]))

    chosen = [None] * n_pts
    for idx in order:
        lbl = str(labels[idx])
        bw = max(0.0145 * len(lbl) * (fontsize / 6.5), 0.055)
        bh = 0.056 * (fontsize / 6.5)
        best_sc, best_cfg = 1e18, None
        for dx, dy, ha in cands:
            tx, ty = nx[idx] + dx, ny[idx] + dy
            bx0 = tx if ha == "left" else tx - bw
            bx1 = tx + bw if ha == "left" else tx
            by0, by1 = ty - 0.5 * bh, ty + 0.5 * bh
            box = (bx0, bx1, by0, by1)
            sc = 1.7 * math.hypot(dx, 1.15 * dy) + (0.03 if ha == "right" else 0.0)
            if bx0 < 0.015:
                sc += 700.0 * (0.015 - bx0) + 20.0
            if bx1 > 0.985:
                sc += 700.0 * (bx1 - 0.985) + 20.0
            if by0 < 0.025:
                sc += 700.0 * (0.025 - by0) + 20.0
            if by1 > 0.975:
                sc += 700.0 * (by1 - 0.975) + 20.0
            for j in range(n_pts):
                ov = box_ov(box, (nx[j] - dot_rx, nx[j] + dot_rx, ny[j] - dot_ry, ny[j] + dot_ry))
                if ov > 0:
                    sc += 55000.0 * ov + 55.0
            for pb in placed_boxes:
                ov = box_ov(box, pb)
                if ov > 0:
                    sc += 85000.0 * ov + 85.0
            if sc < best_sc:
                best_sc = sc
                best_cfg = (tx, ty, ha, box, math.hypot(dx, dy))
        chosen[idx] = best_cfg
        placed_boxes.append(best_cfg[3])

    for idx in range(n_pts):
        tx_n, ty_n, ha, _, dist_n = chosen[idx]
        lx_txt = x_lo + tx_n * span_x
        x_txt = (10 ** lx_txt) if x_log else lx_txt
        y_txt = y_lo + ty_n * span_y
        ax.text(x_txt, y_txt, labels[idx], fontsize=fontsize, fontweight="normal", color=INK, va="center", ha=ha)
        if dist_n > 0.034:
            ax.plot([xs[idx], x_txt], [ys[idx], y_txt], color=MUTED_GRAY, lw=0.48, alpha=0.8)


def save_nature_fig(fig, pdf_path, png_path):
    """Export strictly at native 6.00-inch canvas dimensions (no bbox_inches='tight' distortion)."""
    fig.savefig(pdf_path, dpi=600)
    fig.savefig(png_path, dpi=260)
    plt.close(fig)
