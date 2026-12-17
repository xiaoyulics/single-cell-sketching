"""Unified single-cell sketching sampler suite (v5 Flagship Monograph).

Implements 11 sketching methods under an explicit (Law, Measure) interface:
  1. Uniform              : Exact uniform WOR (O(m))
  2. RP+FPS               : Gaussian JL projection + greedy k-center FPS (V4 baseline)
  3. GeoSketch            : Official Hie et al. (2019) plaid-cover geometric sketch
  4. Hopper               : Official DeMeo & Berger (2020) farthest-first traversal (+ Voronoi weights)
  5. Treehopper           : Official DeMeo & Berger (2020) PCA-tree partitioned Hopper
  6. scSampler-B1         : Official Song et al. (2022) exact maximin diversity sketch
  7. scSampler-B16        : Official Song et al. (2022) 16-split scalable maximin sketch
  8. KernelHerding        : Distribution-Based Sketching (Baskaran et al., 2022) via RFF MMD herding
  9. SeuratV5-Leverage    : Hao et al. (2024) fast randomized JL/CountSketch leverage sampler
 10. RLS                  : Exact Ridge Leverage Scores (plus uniform-leverage shrinkage alpha in [0,1])
 11. Coreset              : Feldman-Langberg sensitivity coreset (both V4 guarded score and full FL bound)
 (Plus scValue [Huang et al., 2025] in a declared label-aware oracle stratum.)

Every sampler returns a `SketchResult` containing:
  - indices       : int64 array of shape (m,) in draw order (distinct cells unless iid=True)
  - equal_weights : float64 array of shape (m,) equal to 1/m (unweighted downstream consumption)
  - unbiased_weights : float64 array of shape (m,) giving exact/matched population reconstruction weights
                       (Des Raj sequential martingale weights for successive PPSWOR, Horvitz-Thompson
                        1/(n*pi_i) for pivotal WOR, Voronoi counts/n for Hopper, 1/m for Uniform/KernelHerding)
  - proposal_p    : float64 array of shape (n,) or None (per-cell selection score distribution)
  - elapsed_sec   : float wall-clock selection time in seconds
"""
from __future__ import annotations

from dataclasses import dataclass
import random
import time
from typing import Any, Dict, Optional

import numpy as np
from scipy.spatial.distance import cdist


@dataclass
class SketchResult:
    method: str
    indices: np.ndarray
    equal_weights: np.ndarray
    unbiased_weights: np.ndarray
    hajek_weights: np.ndarray
    proposal_p: Optional[np.ndarray]
    elapsed_sec: float
    meta: Dict[str, Any]


def des_raj_sequential_weights(
    p_selected: np.ndarray,
    p_all: Optional[np.ndarray] = None,
    selected_idx: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact unbiased Des Raj (1956) order-conditioned weights for successive PPSWOR.

    Given ordered draws I_0, ..., I_{m-1} from proposal distribution p (sum_i p_i = 1)
    without replacement, for any finite-population vector a_1, ..., a_n with mean
    mu = (1/n) sum_i a_i, the estimator sum_{s=0}^{m-1} (w_raw[s] / n) a_{I_s}
    is unbiased for mu, where:
        w_raw[s] = ((m - 1 - s) + R_s / p_{I_s}) / m,   R_s = 1 - sum_{r < s} p_{I_r}.
    Accumulates R_s stably from the unsampled tail plus reverse selected suffix sums when
    p_all and selected_idx are provided, avoiding catastrophic cancellation at extreme census tails.
    """
    m = len(p_selected)
    p_sel = np.asarray(p_selected, dtype=np.float64)
    if not np.isfinite(p_sel).all() or np.any(p_sel <= 0):
        raise ValueError("selected proposal probabilities must be finite and strictly positive")
    if p_all is not None and selected_idx is not None:
        p_full = np.asarray(p_all, dtype=np.float64)
        mask_unsampled = np.ones(len(p_full), dtype=bool)
        mask_unsampled[np.asarray(selected_idx, dtype=np.int64)] = False
        unsampled_mass = float(p_full[mask_unsampled].sum())
        rev_suffix = np.cumsum(p_sel[::-1])[::-1]
        rem = unsampled_mass + rev_suffix
        # Enforce exact normalization at s=0 when full vector sums to 1
        rem = rem / float(unsampled_mass + rev_suffix[0])
    else:
        rem = np.empty(m, dtype=np.float64)
        rem[0] = 1.0
        for s in range(1, m):
            rem[s] = rem[s - 1] - p_sel[s - 1]
    if np.any(rem <= 0):
        raise ValueError("nonpositive remaining proposal mass in Ordered Des Raj weights")
    w_total = (np.arange(m - 1, -1, -1, dtype=np.float64) + rem / p_sel) / float(m)
    return w_total


def clean_proposal(p: np.ndarray, floor: float = 1e-18) -> np.ndarray:
    """Validate and apply a single strictly positive proposal floor before drawing and weighting."""
    p = np.asarray(p, dtype=np.float64)
    if not np.isfinite(p).all() or np.any(p < 0) or not p.sum() > 0:
        raise ValueError("invalid proposal")
    p = np.maximum(p / p.sum(), floor)
    p /= p.sum()
    return p


def successive_ppswor_draw(rng: np.random.Generator, p: np.ndarray, m: int) -> np.ndarray:
    """Exact successive PPSWOR in O(n + m log m) via Efraimidis-Spirakis exponential keys.

    Consumes pre-validated positive vector p unchanged so key generation and DR weights match identically.
    """
    p_in = np.asarray(p, dtype=np.float64)
    if not np.isfinite(p_in).all() or np.any(p_in <= 0) or not (1 <= m <= len(p_in)):
        raise ValueError("successive_ppswor_draw requires strictly positive p and 1 <= m <= len(p)")
    keys = rng.exponential(scale=1.0, size=len(p_in)) / p_in
    if m < len(p_in):
        part = np.argpartition(keys, m)[:m]
        order = np.argsort(keys[part], kind="mergesort")
        return part[order].astype(np.int64)
    return np.argsort(keys, kind="mergesort").astype(np.int64)


def calibrate_inclusion_probabilities(p: np.ndarray, m: int) -> np.ndarray:
    """Calibrate pi_i = min(1, tau * p_i) such that sum_i pi_i = m."""
    p = clean_proposal(p)
    if not (1 <= m <= len(p)):
        raise ValueError("invalid budget m for inclusion calibration")
    pi = np.minimum(1.0, m * p)
    for _ in range(80):
        deficit = m - pi.sum()
        if abs(deficit) <= 1e-12:
            break
        free = pi < (1.0 - 1e-12)
        if not np.any(free):
            break
        free_mass = p[free].sum()
        if free_mass <= 0:
            break
        pi[free] = np.minimum(1.0, pi[free] + deficit * (p[free] / free_mass))
    if np.any(pi <= 0) or abs(pi.sum() - m) > 1e-7:
        raise ArithmeticError(f"inclusion calibration failed: sum(pi)={pi.sum()} vs m={m}")
    return pi


def pivotal_ppswor_draw(rng: np.random.Generator, pi: np.ndarray, m: int) -> np.ndarray:
    """Deville-Tille (1998) sequential pivotal sampling without replacement with exact marginal pi_i."""
    n = len(pi)
    perm = rng.permutation(n)
    probs = pi[perm].copy()
    selected = []

    idx_a = 0
    prob_a = probs[0]
    for step in range(1, n):
        idx_b = step
        prob_b = probs[step]
        # Skip deterministic 0 or 1 immediately
        if prob_a >= 1.0 - 1e-12:
            selected.append(perm[idx_a])
            idx_a, prob_a = idx_b, prob_b
            continue
        if prob_a <= 1e-12:
            idx_a, prob_a = idx_b, prob_b
            continue
        if prob_b >= 1.0 - 1e-12:
            selected.append(perm[idx_b])
            continue
        if prob_b <= 1e-12:
            continue

        s = prob_a + prob_b
        u = rng.random()
        if s >= 1.0:
            # One is selected (prob -> 1), the other carries residual s - 1
            denom = 2.0 - s
            win_a = (1.0 - prob_b) / denom if denom > 1e-15 else 0.5
            if u < win_a:
                selected.append(perm[idx_a])
                idx_a, prob_a = idx_b, s - 1.0
            else:
                selected.append(perm[idx_b])
                prob_a = s - 1.0
        else:
            # One is dropped (prob -> 0), the other carries sum s
            if u < (prob_a / s):
                prob_a = s
            else:
                idx_a, prob_a = idx_b, s

    if prob_a >= 0.5:
        selected.append(perm[idx_a])

    sel = np.array(selected, dtype=np.int64)
    if len(sel) != m or len(np.unique(sel)) != m:
        raise ArithmeticError(f"pivotal size invariant violated: got {len(sel)} (unique {len(np.unique(sel))}) vs m={m}")
    return sel


def ridge_leverage_scores(X: np.ndarray, lam: Optional[float] = None):
    """Exact ridge leverage scores via thin SVD of X (n x d) with positive fallback."""
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    if lam is None:
        med = float(np.median(s) ** 2)
        lam = med if med > 0.0 else 1e-6
    w = (s ** 2) / (s ** 2 + lam)
    rls = (U ** 2) @ w
    return rls, float(lam), float(w.sum())


def _make_result(
    method: str,
    n: int,
    indices: np.ndarray,
    elapsed: float,
    unbiased_total_weights: Optional[np.ndarray] = None,
    proposal_p: Optional[np.ndarray] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> SketchResult:
    m = len(indices)
    eq = np.full(m, 1.0 / m, dtype=np.float64)
    if unbiased_total_weights is None:
        unb = eq.copy()
        haj = eq.copy()
    else:
        unb = np.asarray(unbiased_total_weights, dtype=np.float64) / float(n)
        s = unb.sum()
        haj = unb / s if s > 0 else eq.copy()
    return SketchResult(
        method=method,
        indices=np.asarray(indices, dtype=np.int64),
        equal_weights=eq,
        unbiased_weights=unb,
        hajek_weights=haj,
        proposal_p=proposal_p,
        elapsed_sec=float(elapsed),
        meta=meta or {},
    )


def sample_uniform(X: np.ndarray, m: int, seed: int = 0, **kw) -> SketchResult:
    t0 = time.perf_counter()
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=m, replace=False).astype(np.int64)
    dt = time.perf_counter() - t0
    p = np.full(n, 1.0 / n, dtype=np.float64)
    return _make_result("Uniform", n, idx, dt, unbiased_total_weights=np.full(m, n / float(m)), proposal_p=p)


def sample_rpfps(X: np.ndarray, m: int, seed: int = 0, proj_dim: int = 20, **kw) -> SketchResult:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n, d = X.shape
    k = min(d, proj_dim)
    R = rng.standard_normal((d, k)) / np.sqrt(k)
    Y = X @ R
    idx = np.empty(m, dtype=np.int64)
    idx[0] = int(rng.integers(n))
    d2 = ((Y - Y[idx[0]]) ** 2).sum(axis=1)
    for t in range(1, m):
        d2[idx[:t]] = -np.inf
        j = int(np.argmax(d2))
        idx[t] = j
        nd = ((Y - Y[j]) ** 2).sum(axis=1)
        np.minimum(d2, nd, out=d2)
    dt = time.perf_counter() - t0
    return _make_result("RP+FPS", n, idx, dt)


def sample_rls(
    X: np.ndarray,
    m: int,
    seed: int = 0,
    lam: Optional[float] = None,
    alpha: float = 1.0,
    law: str = "successive",
    precomputed_rls: Optional[np.ndarray] = None,
    **kw,
) -> SketchResult:
    t0 = time.perf_counter()
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    if precomputed_rls is None:
        rls, lam_used, deff = ridge_leverage_scores(X, lam=lam)
    else:
        rls = precomputed_rls
        lam_used = float(lam or 0.0)
        deff = float(rls.sum())
    q = rls / rls.sum()
    p = clean_proposal((1.0 - alpha) * (1.0 / n) + alpha * q)

    if law == "iid":
        idx = rng.choice(n, size=m, replace=True, p=p).astype(np.int64)
        w_tot = 1.0 / (m * p[idx])
    elif law == "pivotal":
        pi = calibrate_inclusion_probabilities(p, m)
        idx = pivotal_ppswor_draw(rng, pi, m)
        w_tot = 1.0 / np.maximum(pi[idx], 1e-12)
    else:
        # V4 canonical: successive PPSWOR (Efraimidis-Spirakis exact O(n) draw)
        idx = successive_ppswor_draw(rng, p, m)
        w_tot = des_raj_sequential_weights(p[idx], p_all=p, selected_idx=idx)

    dt = time.perf_counter() - t0
    name = "RLS" if (alpha == 1.0 and law == "successive") else f"RLS(a={alpha:.2g},{law})"
    return _make_result(name, n, idx, dt, unbiased_total_weights=w_tot, proposal_p=p, meta={"lam": lam_used, "deff": deff, "alpha": alpha, "law": law})


def sample_seurat_v5_leverage(X: np.ndarray, m: int, seed: int = 0, sketch_rows: int = 512, **kw) -> SketchResult:
    """Seurat v5 style fast randomized JL/CountSketch approximate leverage-score sampler."""
    t0 = time.perf_counter()
    n, d = X.shape
    rng = np.random.default_rng(seed)
    # CountSketch S * X of shape (r_sketch, d) in O(nnz(X)) = O(nd) time, avoiding O(nd^2) full SVD!
    r_sketch = max(4 * d, min(sketch_rows, n))
    buckets = rng.integers(0, r_sketch, size=n)
    signs = rng.choice(np.array([-1.0, 1.0]), size=n)
    SX = np.zeros((r_sketch, d), dtype=np.float64)
    np.add.at(SX, buckets, X * signs[:, None])
    # QR / SVD of tiny (r_sketch x d) matrix costs O(r_sketch * d^2) = O(d^3)
    _, s_sk, Vt_sk = np.linalg.svd(SX, full_matrices=False)
    lam = float(np.median(s_sk) ** 2)
    inv_root = Vt_sk.T * (1.0 / np.sqrt(s_sk ** 2 + lam))[None, :]
    # Randomized JL column compression to p_jl = 25 dims
    p_jl = min(d, 25)
    G_jl = rng.standard_normal((d, p_jl)) / np.sqrt(p_jl)
    M_proj = inv_root @ G_jl
    lev_approx = ((X @ M_proj) ** 2).sum(axis=1)
    p = clean_proposal(lev_approx)
    idx = successive_ppswor_draw(rng, p, m)
    w_tot = des_raj_sequential_weights(p[idx])
    dt = time.perf_counter() - t0
    return _make_result("SeuratV5-Lev", n, idx, dt, unbiased_total_weights=w_tot, proposal_p=p)


def sample_coreset(X: np.ndarray, m: int, seed: int = 0, k: Optional[int] = None, full_fl: bool = False, guard: bool = True, **kw) -> SketchResult:
    """Sensitivity coreset sampler (both V4 guarded score and full Feldman-Langberg sensitivity bound)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n, d = X.shape
    if k is None:
        k = min(2 * d, 30)
    centers = [int(rng.integers(n))]
    d2 = ((X - X[centers[0]]) ** 2).sum(axis=1)
    for _ in range(k - 1):
        tot = d2.sum()
        if tot <= 1e-18:
            c = int(rng.integers(n))
        else:
            c = int(rng.choice(n, p=d2 / tot))
        centers.append(c)
        np.minimum(d2, ((X - X[c]) ** 2).sum(axis=1), out=d2)
    B = X[centers]
    D = cdist(X, B, "sqeuclidean")
    assign = D.argmin(axis=1)
    dist2 = D.min(axis=1)
    csize = np.bincount(assign, minlength=k).astype(np.float64)
    total_cost = dist2.sum() + 1e-12

    if full_fl:
        # Capped benchmark Feldman-Langberg sensitivity variant (b = min(2d, 30), capped multiplier a <= 50;
        # distinct from the idealized k-specific certified construction in Algorithm 2):
        Xc = X - X.mean(axis=0, keepdims=True)
        svals = np.linalg.svd(Xc, full_matrices=False, compute_uv=False)
        lb_opt = float((svals[min(k - 1, len(svals)) :] ** 2).sum()) if (k - 1) < len(svals) else 0.0
        a0 = min(50.0, max(1.0, total_cost / max(lb_opt, 1e-9))) if lb_opt > 1e-9 else 2.0
        h_i = dist2 / total_cost
        H_j = np.bincount(assign, weights=h_i, minlength=k)
        nj = np.maximum(csize[assign], 1.0)
        sens = 2.0 * a0 * h_i + 4.0 * a0 * (H_j[assign] / nj) + 4.0 / nj
        name = "Coreset-FL"
    else:
        if guard:
            sens = dist2 / total_cost + 1.0 / (np.maximum(csize[assign], 1.0) * k)
            name = "Coreset"
        else:
            sens = dist2 / total_cost + 1e-15
            name = "Coreset-NoGuard"

    p = clean_proposal(sens)
    idx = successive_ppswor_draw(rng, p, m)
    w_tot = des_raj_sequential_weights(p[idx])
    dt = time.perf_counter() - t0
    return _make_result(name, n, idx, dt, unbiased_total_weights=w_tot, proposal_p=p, meta={"total_sensitivity": float(sens.sum())})


def sample_kernel_herding(X: np.ndarray, m: int, seed: int = 0, n_rff: int = 512, **kw) -> SketchResult:
    """Distribution-Based Sketching (Baskaran et al., 2022): Random Fourier Features MMD Kernel Herding."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n, d = X.shape
    # Estimate median pairwise Euclidean distance on 1024 random pairs for RBF bandwidth sigma
    sub_a = rng.integers(0, n, size=1024)
    sub_b = rng.integers(0, n, size=1024)
    dists = np.linalg.norm(X[sub_a] - X[sub_b], axis=1)
    pos = dists[dists > 0]
    sigma = float(np.median(pos)) if len(pos) > 0 else 1.0
    # Random Fourier Features: phi(x) = sqrt(2/D) cos(x W + b), shape (n, D)
    W = rng.standard_normal((d, n_rff)) / sigma
    b = rng.uniform(0.0, 2.0 * np.pi, size=n_rff)
    Phi = np.cos(X @ W + b) * np.sqrt(2.0 / n_rff)
    mu_target = Phi.mean(axis=0)  # Empirical kernel mean embedding

    # Frank-Wolfe / Kernel Herding greedy conditional gradient without replacement:
    # At step t (0-indexed), choose argmax_{i not selected} <Phi_i, (t+1)*mu_target - sum_{s<t} Phi_{I_s}>
    # Equivalently maintain residual r = mu_target - current_sum / (t+1), or directional score s_i:
    # Let S_sum = sum_{s<t} Phi_{I_s}. Objective || (S_sum + Phi_i)/(t+1) - mu_target ||^2
    # Since ||Phi_i||^2 = 1 (approx constant; exact if we include -0.5||Phi_i||^2):
    norm2 = (Phi ** 2).sum(axis=1)
    proj_mu = Phi @ mu_target  # precompute <Phi_i, mu_target> in O(n D)
    s_sum = np.zeros(n_rff, dtype=np.float64)
    chosen_mask = np.zeros(n, dtype=bool)
    idx = np.empty(m, dtype=np.int64)

    for t in range(m):
        # Minimize || S_sum + Phi_i - (t+1) mu_target ||^2
        # = const + ||Phi_i||^2 + 2 <Phi_i, S_sum> - 2(t+1)<Phi_i, mu_target>
        if t == 0:
            scores = 2.0 * proj_mu - norm2
        else:
            scores = 2.0 * (t + 1.0) * proj_mu - 2.0 * (Phi @ s_sum) - norm2
        scores[chosen_mask] = -np.inf
        best = int(np.argmax(scores))
        idx[t] = best
        chosen_mask[best] = True
        s_sum += Phi[best]

    dt = time.perf_counter() - t0
    return _make_result("KernelHerding", n, idx, dt, unbiased_total_weights=np.full(m, n / float(m)))


def sample_geosketch(X: np.ndarray, m: int, seed: int = 0, **kw) -> SketchResult:
    import geosketch
    t0 = time.perf_counter()
    n = X.shape[0]
    py_state = random.getstate()
    np_state = np.random.get_state()
    try:
        random.seed(seed)
        np.random.seed(seed)
        idx = np.asarray(
            geosketch.gs(X, m, replace=False, alpha=0.1, max_iter=200, one_indexed=False, verbose=0),
            dtype=np.int64,
        )
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
    # GeoSketch returns sorted indices; if <m or >m (rare binary-search edge case), top-up/trim deterministically
    idx = np.unique(idx)
    if len(idx) > m:
        rng = np.random.default_rng(seed)
        idx = idx[rng.choice(len(idx), size=m, replace=False)]
    elif len(idx) < m:
        rng = np.random.default_rng(seed)
        rem = np.setdiff1d(np.arange(n, dtype=np.int64), idx, assume_unique=True)
        idx = np.concatenate([idx, rng.choice(rem, size=m - len(idx), replace=False)])
    dt = time.perf_counter() - t0
    return _make_result("GeoSketch", n, idx, dt)


def sample_scsampler(X: np.ndarray, m: int, seed: int = 0, random_split: int = 1, **kw) -> SketchResult:
    from scsampler import scsampler
    t0 = time.perf_counter()
    n = X.shape[0]
    split = min(random_split, m)
    res = scsampler(X, n_obs=m, copy=False, random_state=seed, random_split=split)
    idx = np.asarray(res[1] if isinstance(res, tuple) else res, dtype=np.int64).ravel()
    idx = np.unique(idx)
    if len(idx) > m:
        idx = idx[:m]
    elif len(idx) < m:
        rng = np.random.default_rng(seed)
        rem = np.setdiff1d(np.arange(n, dtype=np.int64), idx, assume_unique=True)
        idx = np.concatenate([idx, rng.choice(rem, size=m - len(idx), replace=False)])
    dt = time.perf_counter() - t0
    tag = f"scSampler-B{random_split}"
    return _make_result(tag, n, idx, dt)


def sample_hopper(X: np.ndarray, m: int, seed: int = 0, **kw) -> SketchResult:
    from treehopper import hopper
    t0 = time.perf_counter()
    n = X.shape[0]
    py_state = random.getstate()
    np_state = np.random.get_state()
    try:
        random.seed(seed)
        np.random.seed(seed)
        h = hopper(X)
        h.hop(m)
        idx = np.asarray(h.path[:m], dtype=np.int64)
        wts = np.asarray(h.get_wts()[:m], dtype=np.float64)
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
    dt = time.perf_counter() - t0
    return _make_result("Hopper", n, idx, dt, unbiased_total_weights=wts, meta={"voronoi_weights": True})


def sample_treehopper(X: np.ndarray, m: int, seed: int = 0, max_partition_size: int = 1000, **kw) -> SketchResult:
    from treehopper import treehopper, PCATreePartition
    t0 = time.perf_counter()
    n = X.shape[0]
    py_state = random.getstate()
    np_state = np.random.get_state()
    try:
        random.seed(seed)
        np.random.seed(seed)
        th = treehopper(X, partition=PCATreePartition, max_partition_size=max_partition_size)
        th.hop(m)
        idx = np.asarray(th.path[:m], dtype=np.int64)
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
    idx = np.unique(idx)
    if len(idx) < m:
        rng = np.random.default_rng(seed)
        rem = np.setdiff1d(np.arange(n, dtype=np.int64), idx, assume_unique=True)
        idx = np.concatenate([idx, rng.choice(rem, size=m - len(idx), replace=False)])
    elif len(idx) > m:
        idx = idx[:m]
    dt = time.perf_counter() - t0
    return _make_result("Treehopper", n, idx, dt)


ALL_LABEL_FREE_SAMPLERS = {
    "Uniform": sample_uniform,
    "RP+FPS": sample_rpfps,
    "GeoSketch": sample_geosketch,
    "Hopper": sample_hopper,
    "Treehopper": sample_treehopper,
    "scSampler-B1": lambda X, m, seed=0, **kw: sample_scsampler(X, m, seed=seed, random_split=1, **kw),
    "scSampler-B16": lambda X, m, seed=0, **kw: sample_scsampler(X, m, seed=seed, random_split=16, **kw),
    "KernelHerding": sample_kernel_herding,
    "SeuratV5-Lev": sample_seurat_v5_leverage,
    "RLS": sample_rls,
    "Coreset": lambda X, m, seed=0, **kw: sample_coreset(X, m, seed=seed, full_fl=False, guard=True, **kw),
    "Coreset-FL": lambda X, m, seed=0, **kw: sample_coreset(X, m, seed=seed, full_fl=True, guard=True, **kw),
}
