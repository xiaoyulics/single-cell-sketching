"""Selection laws, proposal distributions, and O(m) Ordered Des Raj reconstruction weights."""
from __future__ import annotations

from dataclasses import dataclass
import random
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.spatial.distance import cdist


@dataclass
class SketchResult:
    """Container for a single-cell sketch decoupling selection law from reconstruction measure.

    Attributes
    ----------
    method : str
        Canonical name of the selection mechanism.
    n_population : int
        Full reference cohort size n.
    indices : np.ndarray
        Ordered int64 array of shape (m,) giving drawn cell indices (I_1, ..., I_m).
    equal_weights : np.ndarray
        Uniform raw weights 1/m of shape (m,).
    des_raj_weights : Optional[np.ndarray]
        Exact population-unbiased Ordered Des Raj weights W_i^DR of shape (m,) satisfying
        E[W_i^DR] = 1/n for every cell i under Class-P successive PPSWOR proposals
        (None for deterministic greedy Class-D or box-stratified Class-B mechanisms).
    unbiased_weights : np.ndarray
        Matched reconstruction weights of shape (m,): equals `des_raj_weights` for Class-P
        successive PPSWOR, 1/(n * pi_i) for pivotal WOR, and `equal_weights` otherwise.
    self_normalized_weights : np.ndarray
        Unit-sum normalized reconstruction weights w_t / sum_s w_s of shape (m,).
    proposal_p : Optional[np.ndarray]
        Full length-n selection proposal distribution p (sum_i p_i = 1) when defined.
    remaining_mass : Optional[np.ndarray]
        Sequential remaining proposal masses R_t = 1 - sum_{s < t} p_{I_s} of shape (m,).
    law_class : str
        Conditional-law class: 'P' (full-support sequential proposal), 'B' (box-restricted),
        or 'D' (conditionally deterministic post-seed traversal).
    elapsed_sec : float
        Wall-clock selection time in seconds.
    meta : Dict[str, Any]
        Additional diagnostic metadata (regularization penalty, effective dimension, etc.).
    """

    method: str
    n_population: int
    indices: np.ndarray
    equal_weights: np.ndarray
    des_raj_weights: Optional[np.ndarray]
    unbiased_weights: np.ndarray
    self_normalized_weights: np.ndarray
    proposal_p: Optional[np.ndarray]
    remaining_mass: Optional[np.ndarray]
    law_class: str
    elapsed_sec: float
    meta: Dict[str, Any]

    @property
    def hajek_weights(self) -> np.ndarray:
        """Backward-compatible alias for unit-sum self-normalized weights."""
        return self.self_normalized_weights


def clean_proposal(p: np.ndarray, floor: float = 1e-18) -> np.ndarray:
    """Normalize a nonnegative score vector and apply a strictly positive probability floor."""
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 1 or len(p) == 0 or not np.isfinite(p).all() or np.any(p < 0) or not (p.sum() > 0):
        raise ValueError("Proposal vector p must be a finite, 1D nonnegative array with positive sum.")
    p = np.maximum(p / p.sum(), floor)
    p /= p.sum()
    return p


def des_raj_weights(
    p_selected: np.ndarray,
    n_population: int,
    p_all: Optional[np.ndarray] = None,
    selected_idx: Optional[np.ndarray] = None,
    return_remaining: bool = False,
):
    """Closed-form O(m) Ordered Des Raj (1956) weights for successive PPSWOR draws.

    For an ordered sequence I_1, ..., I_m drawn without replacement from proposal p (sum_i p_i = 1),
    returns population-scale weights
        W_{I_t}^DR = (m - t + R_t / p_{I_t}) / (m * n),   t = 1, ..., m,
    satisfying E[W_i^DR] = 1 / n for every cell i = 1, ..., n and variance-dominating
    m independent Hansen-Hurwitz draws from the same proposal p (Theorem 3.1).
    """
    m = len(p_selected)
    if not (1 <= m <= n_population):
        raise ValueError(f"Invalid sketch size m={m} for population size n={n_population}.")
    p_sel = np.asarray(p_selected, dtype=np.float64)
    if not np.isfinite(p_sel).all() or np.any(p_sel <= 0):
        raise ValueError("Selected proposal probabilities must be finite and strictly positive.")

    if p_all is not None and selected_idx is not None:
        p_full = np.asarray(p_all, dtype=np.float64)
        mask_unsampled = np.ones(len(p_full), dtype=bool)
        mask_unsampled[np.asarray(selected_idx, dtype=np.int64)] = False
        unsampled_mass = float(p_full[mask_unsampled].sum())
        rev_suffix = np.cumsum(p_sel[::-1])[::-1]
        rem = unsampled_mass + rev_suffix
        rem = rem / float(unsampled_mass + rev_suffix[0])
    else:
        rem = np.empty(m, dtype=np.float64)
        rem[0] = 1.0
        for s in range(1, m):
            rem[s] = rem[s - 1] - p_sel[s - 1]

    if np.any(rem <= 0):
        raise ValueError("Nonpositive remaining proposal mass encountered in Ordered Des Raj weights.")

    w_pop = (np.arange(m - 1, -1, -1, dtype=np.float64) + rem / p_sel) / (float(m) * float(n_population))
    if return_remaining:
        return w_pop, rem
    return w_pop


def successive_ppswor_draw(rng: np.random.Generator, p: np.ndarray, m: int) -> np.ndarray:
    """Exact successive PPSWOR in O(n + m log m) expected time via Efraimidis-Spirakis keys."""
    p_in = np.asarray(p, dtype=np.float64)
    if not np.isfinite(p_in).all() or np.any(p_in <= 0) or not (1 <= m <= len(p_in)):
        raise ValueError("successive_ppswor_draw requires strictly positive p and 1 <= m <= len(p).")
    keys = rng.exponential(scale=1.0, size=len(p_in)) / p_in
    if m < len(p_in):
        part = np.argpartition(keys, m)[:m]
        order = np.argsort(keys[part], kind="mergesort")
        return part[order].astype(np.int64)
    return np.argsort(keys, kind="mergesort").astype(np.int64)


def ridge_leverage_scores(
    X: np.ndarray,
    lam: Optional[float] = None,
) -> Tuple[np.ndarray, float, float]:
    """Compute exact per-cell regularized ridge leverage scores (Definition 2.2).

    Parameters
    ----------
    X : np.ndarray of shape (n, d)
        Reference cell embedding matrix (e.g., 50 principal components).
    lam : Optional[float]
        Ridge penalty lambda on G = (1/n) X^T X. Defaults to median(sigma_{1:d})^2 / n
        with positive fallback 1e-6 / n if the median singular value vanishes.

    Returns
    -------
    ell : np.ndarray of shape (n,)
        Per-cell ridge leverage scores ell_i = (1/n) x_i^T (G + lam I_d)^{-1} x_i.
    lam_used : float
        Regularization penalty lambda applied to G.
    deff : float
        Effective statistical dimension tau = sum_i ell_i.
    """
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    if len(s) < d:
        s_padded = np.pad(s, (0, d - len(s)))
    else:
        s_padded = s
    if lam is None:
        med_sq = float(np.median(s_padded) ** 2)
        lam_used = (med_sq / float(n)) if med_sq > 0.0 else (1e-6 / float(n))
    else:
        lam_used = float(lam)
    n_lam = float(n) * lam_used
    w = (s ** 2) / (s ** 2 + n_lam)
    ell = (U ** 2) @ w
    return ell, lam_used, float(w.sum())


def _build_result(
    method: str,
    n: int,
    indices: np.ndarray,
    elapsed: float,
    law_class: str,
    des_raj_w: Optional[np.ndarray] = None,
    unbiased_w: Optional[np.ndarray] = None,
    proposal_p: Optional[np.ndarray] = None,
    remaining_mass: Optional[np.ndarray] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> SketchResult:
    idx = np.asarray(indices, dtype=np.int64)
    m = len(idx)
    eq = np.full(m, 1.0 / float(m), dtype=np.float64)
    if unbiased_w is None:
        unb = des_raj_w.copy() if des_raj_w is not None else eq.copy()
    else:
        unb = np.asarray(unbiased_w, dtype=np.float64)
    s = float(unb.sum())
    norm_w = (unb / s) if s > 0 else eq.copy()
    return SketchResult(
        method=method,
        n_population=n,
        indices=idx,
        equal_weights=eq,
        des_raj_weights=des_raj_w,
        unbiased_weights=unb,
        self_normalized_weights=norm_w,
        proposal_p=proposal_p,
        remaining_mass=remaining_mass,
        law_class=law_class,
        elapsed_sec=float(elapsed),
        meta=meta or {},
    )


def sample_uniform(X: np.ndarray, m: int, seed: int = 0) -> SketchResult:
    t0 = time.perf_counter()
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    p = np.full(n, 1.0 / float(n), dtype=np.float64)
    idx = rng.choice(n, size=m, replace=False).astype(np.int64)
    dt = time.perf_counter() - t0
    eq = np.full(m, 1.0 / float(m), dtype=np.float64)
    rem = 1.0 - np.arange(m, dtype=np.float64) / float(n)
    return _build_result(
        "Uniform", n, idx, dt, law_class="P", des_raj_w=None, unbiased_w=eq, proposal_p=p, remaining_mass=rem
    )


def sample_rls(
    X: np.ndarray,
    m: int,
    seed: int = 0,
    alpha: float = 1.0,
    lam: Optional[float] = None,
    law: str = "successive",
    precomputed_ell: Optional[np.ndarray] = None,
) -> SketchResult:
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("Shrinkage parameter alpha must lie in [0, 1].")
    t0 = time.perf_counter()
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    if precomputed_ell is None:
        ell, lam_used, deff = ridge_leverage_scores(X, lam=lam)
    else:
        ell = np.asarray(precomputed_ell, dtype=np.float64)
        lam_used = float(lam or 0.0)
        deff = float(ell.sum())
    q = ell / ell.sum()
    p = clean_proposal((1.0 - alpha) * (1.0 / float(n)) + alpha * q)

    if law == "iid":
        idx = rng.choice(n, size=m, replace=True, p=p).astype(np.int64)
        w_hh = 1.0 / (float(m) * float(n) * p[idx])
        dt = time.perf_counter() - t0
        return _build_result(
            f"RLS(alpha={alpha:.2g},iid)",
            n,
            idx,
            dt,
            law_class="P",
            des_raj_w=None,
            unbiased_w=w_hh,
            proposal_p=p,
            remaining_mass=np.ones(m, dtype=np.float64),
            meta={"lam": lam_used, "deff": deff, "alpha": alpha, "law": "iid"},
        )

    idx = successive_ppswor_draw(rng, p, m)
    w_dr, rem = des_raj_weights(p[idx], n_population=n, p_all=p, selected_idx=idx, return_remaining=True)
    dt = time.perf_counter() - t0
    name = "RLS" if alpha == 1.0 else f"RLS(alpha={alpha:.2g})"
    return _build_result(
        name,
        n,
        idx,
        dt,
        law_class="P",
        des_raj_w=w_dr,
        unbiased_w=w_dr,
        proposal_p=p,
        remaining_mass=rem,
        meta={"lam": lam_used, "deff": deff, "alpha": alpha, "law": "successive"},
    )


def sample_seurat_v5_leverage(
    X: np.ndarray,
    m: int,
    seed: int = 0,
    sketch_rows: int = 512,
) -> SketchResult:
    t0 = time.perf_counter()
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    rng = np.random.default_rng(seed)
    s_rows = max(4 * d, min(sketch_rows, n))
    buckets = rng.integers(0, s_rows, size=n)
    signs = rng.choice(np.array([-1.0, 1.0]), size=n)
    SX = np.zeros((s_rows, d), dtype=np.float64)
    np.add.at(SX, buckets, X * signs[:, None])
    _, s_sk, Vt_sk = np.linalg.svd(SX, full_matrices=False)
    med_sq = float(np.median(s_sk) ** 2)
    lam_sk = med_sq if med_sq > 0 else 1e-6
    inv_root = Vt_sk.T * (1.0 / np.sqrt(s_sk ** 2 + lam_sk))[None, :]
    r_jl = min(d, 25)
    G_jl = rng.standard_normal((d, r_jl)) / np.sqrt(r_jl)
    lev_approx = ((X @ (inv_root @ G_jl)) ** 2).sum(axis=1)
    p = clean_proposal(lev_approx)
    idx = successive_ppswor_draw(rng, p, m)
    w_dr, rem = des_raj_weights(p[idx], n_population=n, p_all=p, selected_idx=idx, return_remaining=True)
    dt = time.perf_counter() - t0
    return _build_result("SeuratV5-Lev", n, idx, dt, law_class="P", des_raj_w=w_dr, proposal_p=p, remaining_mass=rem)


def sample_coreset(
    X: np.ndarray,
    m: int,
    seed: int = 0,
    pilot_centers: Optional[int] = None,
    full_fl: bool = False,
    guard: bool = True,
) -> SketchResult:
    t0 = time.perf_counter()
    X = np.asarray(X, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n, d = X.shape
    b = min(2 * d, 30) if pilot_centers is None else int(pilot_centers)
    b = max(1, min(b, n))

    centers = [int(rng.integers(n))]
    d2 = ((X - X[centers[0]]) ** 2).sum(axis=1)
    for _ in range(b - 1):
        tot = float(d2.sum())
        c = int(rng.integers(n)) if tot <= 1e-18 else int(rng.choice(n, p=d2 / tot))
        centers.append(c)
        np.minimum(d2, ((X - X[c]) ** 2).sum(axis=1), out=d2)

    D = cdist(X, X[centers], "sqeuclidean")
    assign = D.argmin(axis=1)
    dist2 = D.min(axis=1)
    csize = np.bincount(assign, minlength=b).astype(np.float64)
    total_cost = float(dist2.sum()) + 1e-12

    if full_fl:
        Xc = X - X.mean(axis=0, keepdims=True)
        svals = np.linalg.svd(Xc, full_matrices=False, compute_uv=False)
        lb_opt = float((svals[min(b - 1, len(svals)) :] ** 2).sum()) if (b - 1) < len(svals) else 0.0
        a0 = min(50.0, max(1.0, total_cost / max(lb_opt, 1e-9))) if lb_opt > 1e-9 else 2.0
        h_i = dist2 / total_cost
        H_j = np.bincount(assign, weights=h_i, minlength=b)
        nj = np.maximum(csize[assign], 1.0)
        sens = 2.0 * a0 * h_i + 4.0 * a0 * (H_j[assign] / nj) + 4.0 / nj
        name = "Coreset-FL"
    else:
        if guard:
            sens = dist2 / total_cost + 1.0 / (np.maximum(csize[assign], 1.0) * float(b))
            name = "Coreset"
        else:
            sens = dist2 / total_cost + 1e-15
            name = "Coreset-NoGuard"

    p = clean_proposal(sens)
    idx = successive_ppswor_draw(rng, p, m)
    w_dr, rem = des_raj_weights(p[idx], n_population=n, p_all=p, selected_idx=idx, return_remaining=True)
    dt = time.perf_counter() - t0
    return _build_result(
        name,
        n,
        idx,
        dt,
        law_class="P",
        des_raj_w=w_dr,
        proposal_p=p,
        remaining_mass=rem,
        meta={"pilot_centers": b, "envelope_sum": float(sens.sum())},
    )


def sample_rpfps(X: np.ndarray, m: int, seed: int = 0, proj_dim: int = 20) -> SketchResult:
    t0 = time.perf_counter()
    X = np.asarray(X, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n, d = X.shape
    r = min(d, proj_dim)
    R = rng.standard_normal((d, r)) / np.sqrt(r)
    Y = X @ R
    idx = np.empty(m, dtype=np.int64)
    idx[0] = int(rng.integers(n))
    d2 = ((Y - Y[idx[0]]) ** 2).sum(axis=1)
    for t in range(1, m):
        d2[idx[:t]] = -np.inf
        j = int(np.argmax(d2))
        idx[t] = j
        np.minimum(d2, ((Y - Y[j]) ** 2).sum(axis=1), out=d2)
    dt = time.perf_counter() - t0
    return _build_result("RP+FPS", n, idx, dt, law_class="D")


def sample_kernel_herding(X: np.ndarray, m: int, seed: int = 0, n_rff: int = 512) -> SketchResult:
    t0 = time.perf_counter()
    X = np.asarray(X, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n, d = X.shape
    sub_a = rng.integers(0, n, size=1024)
    sub_b = rng.integers(0, n, size=1024)
    dists = np.linalg.norm(X[sub_a] - X[sub_b], axis=1)
    pos = dists[dists > 0]
    sigma = float(np.median(pos)) if len(pos) > 0 else 1.0

    W = rng.standard_normal((d, n_rff)) / sigma
    b = rng.uniform(0.0, 2.0 * np.pi, size=n_rff)
    Phi = np.cos(X @ W + b) * np.sqrt(2.0 / float(n_rff))
    mu_target = Phi.mean(axis=0)

    norm2 = (Phi ** 2).sum(axis=1)
    proj_mu = Phi @ mu_target
    s_sum = np.zeros(n_rff, dtype=np.float64)
    chosen_mask = np.zeros(n, dtype=bool)
    idx = np.empty(m, dtype=np.int64)

    for t in range(m):
        scores = (2.0 * proj_mu - norm2) if t == 0 else (2.0 * (t + 1.0) * proj_mu - 2.0 * (Phi @ s_sum) - norm2)
        scores[chosen_mask] = -np.inf
        best = int(np.argmax(scores))
        idx[t] = best
        chosen_mask[best] = True
        s_sum += Phi[best]

    dt = time.perf_counter() - t0
    return _build_result("KernelHerding", n, idx, dt, law_class="D")


def sample_geosketch(X: np.ndarray, m: int, seed: int = 0) -> SketchResult:
    try:
        import geosketch
    except ImportError as exc:
        raise ImportError("Install `geosketch` (`pip install geosketch`) to run GeoSketch.") from exc
    t0 = time.perf_counter()
    n = X.shape[0]
    py_state, np_state = random.getstate(), np.random.get_state()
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
    idx = np.unique(idx)
    rng = np.random.default_rng(seed)
    if len(idx) > m:
        idx = idx[rng.choice(len(idx), size=m, replace=False)]
    elif len(idx) < m:
        rem = np.setdiff1d(np.arange(n, dtype=np.int64), idx, assume_unique=True)
        idx = np.concatenate([idx, rng.choice(rem, size=m - len(idx), replace=False)])
    dt = time.perf_counter() - t0
    return _build_result("GeoSketch", n, idx, dt, law_class="B")


def sample_scsampler(X: np.ndarray, m: int, seed: int = 0, random_split: int = 16) -> SketchResult:
    try:
        from scsampler import scsampler
    except ImportError as exc:
        raise ImportError("Install `scsampler` (`pip install scsampler`) to run scSampler.") from exc
    t0 = time.perf_counter()
    n = X.shape[0]
    split = min(random_split, m)
    res = scsampler(X, n_obs=m, copy=False, random_state=seed, random_split=split)
    idx = np.unique(np.asarray(res[1] if isinstance(res, tuple) else res, dtype=np.int64).ravel())
    rng = np.random.default_rng(seed)
    if len(idx) > m:
        idx = idx[:m]
    elif len(idx) < m:
        rem = np.setdiff1d(np.arange(n, dtype=np.int64), idx, assume_unique=True)
        idx = np.concatenate([idx, rng.choice(rem, size=m - len(idx), replace=False)])
    dt = time.perf_counter() - t0
    return _build_result(f"scSampler-B{random_split}", n, idx, dt, law_class="D")


def sample_hopper(X: np.ndarray, m: int, seed: int = 0, partitioned: bool = False, max_partition_size: int = 1000) -> SketchResult:
    try:
        from treehopper import hopper, treehopper, PCATreePartition
    except ImportError as exc:
        raise ImportError("Install `treehopper` (https://github.com/bendemeo/hopper) to run Hopper/Treehopper.") from exc
    t0 = time.perf_counter()
    n = X.shape[0]
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        random.seed(seed)
        np.random.seed(seed)
        if partitioned:
            th = treehopper(X, partition=PCATreePartition, max_partition_size=max_partition_size)
            th.hop(m)
            idx = np.unique(np.asarray(th.path[:m], dtype=np.int64))
        else:
            h = hopper(X)
            h.hop(m)
            idx = np.asarray(h.path[:m], dtype=np.int64)
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
    rng = np.random.default_rng(seed)
    if len(idx) < m:
        rem = np.setdiff1d(np.arange(n, dtype=np.int64), idx, assume_unique=True)
        idx = np.concatenate([idx, rng.choice(rem, size=m - len(idx), replace=False)])
    elif len(idx) > m:
        idx = idx[:m]
    dt = time.perf_counter() - t0
    return _build_result("Treehopper" if partitioned else "Hopper", n, idx, dt, law_class="D")


def sketch(
    X: np.ndarray,
    m: int,
    method: str = "rls",
    seed: int = 0,
    alpha: float = 1.0,
    **kwargs,
) -> SketchResult:
    """Unified entry point for single-cell subsampling across all 12 label-free mechanisms.

    Parameters
    ----------
    X : np.ndarray of shape (n, d)
        Cell feature matrix (e.g., 50 principal components).
    m : int
        Target sketch budget (1 <= m <= n).
    method : str
        One of {'rls', 'uniform', 'seurat_v5', 'coreset', 'coreset_fl', 'rpfps',
        'kernel_herding', 'geosketch', 'hopper', 'treehopper', 'scsampler_b1', 'scsampler_b16'}.
    seed : int
        Random seed.
    alpha : float
        Uniform-leverage mixing parameter in [0, 1] for 'rls' (default 1.0).
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D matrix X of shape (n, d), got shape {X.shape}.")
    n = X.shape[0]
    if not (1 <= m <= n):
        raise ValueError(f"Budget m={m} must satisfy 1 <= m <= n={n}.")

    key = method.strip().lower().replace("-", "_")
    if key == "uniform":
        return sample_uniform(X, m, seed=seed)
    if key == "rls":
        return sample_rls(X, m, seed=seed, alpha=alpha, **kwargs)
    if key in {"seurat_v5", "seuratv5_lev", "seurat_v5_leverage"}:
        return sample_seurat_v5_leverage(X, m, seed=seed, **kwargs)
    if key == "coreset":
        return sample_coreset(X, m, seed=seed, full_fl=False, guard=True, **kwargs)
    if key == "coreset_fl":
        return sample_coreset(X, m, seed=seed, full_fl=True, guard=True, **kwargs)
    if key in {"rpfps", "rp+fps"}:
        return sample_rpfps(X, m, seed=seed, **kwargs)
    if key in {"kernel_herding", "kernelherding"}:
        return sample_kernel_herding(X, m, seed=seed, **kwargs)
    if key == "geosketch":
        return sample_geosketch(X, m, seed=seed)
    if key == "hopper":
        return sample_hopper(X, m, seed=seed, partitioned=False, **kwargs)
    if key == "treehopper":
        return sample_hopper(X, m, seed=seed, partitioned=True, **kwargs)
    if key == "scsampler_b1":
        return sample_scsampler(X, m, seed=seed, random_split=1)
    if key in {"scsampler_b16", "scsampler"}:
        return sample_scsampler(X, m, seed=seed, random_split=16)
    raise ValueError(f"Unknown sketching method '{method}'.")
