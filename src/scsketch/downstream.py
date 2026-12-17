"""Downstream task interfaces consuming per-cell reconstruction weights (Section 2.3)."""
from __future__ import annotations

from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

from .samplers import SketchResult, ridge_leverage_scores


def whitened_gram_error(
    X: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    lam: Optional[float] = None,
) -> float:
    """Whitened regularized Gram operator-norm error ||A^{-1/2}(G_hat - G)A^{-1/2}||_op."""
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    if lam is None:
        _, lam, _ = ridge_leverage_scores(X)
    G = (X.T @ X) / float(n)
    A = G + float(lam) * np.eye(d, dtype=np.float64)
    Xs = X[np.asarray(indices, dtype=np.int64)]
    w = np.asarray(weights, dtype=np.float64)
    G_hat = (Xs.T * w) @ Xs

    eigvals, eigvecs = np.linalg.eigh(A)
    inv_sqrt_A = (eigvecs * (1.0 / np.sqrt(np.maximum(eigvals, 1e-18)))) @ eigvecs.T
    diff = inv_sqrt_A @ (G_hat - G) @ inv_sqrt_A
    return float(np.linalg.norm(diff, ord=2))


def weighted_kmeans(
    X: np.ndarray,
    sketch_res: SketchResult,
    n_clusters: int,
    use_des_raj: bool = True,
    assign: Literal["direct", "1nn"] = "direct",
    n_init: int = 5,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit sample-weighted Lloyd k-means on a sketch and assign full-cohort labels.

    Returns
    -------
    cohort_labels : np.ndarray of shape (n,)
        Full-cohort cluster assignments under 'direct' nearest-center or '1nn' sketch propagation.
    sketch_labels : np.ndarray of shape (m,)
        Fitted cluster labels on the m sketched cells.
    centers : np.ndarray of shape (n_clusters, d)
        Fitted k-means centroids in embedding space.
    """
    X = np.asarray(X, dtype=np.float64)
    Xs = X[sketch_res.indices]
    if use_des_raj:
        if sketch_res.des_raj_weights is None and sketch_res.method != "Uniform":
            raise ValueError(
                f"Method '{sketch_res.method}' (law class {sketch_res.law_class}) does not admit Ordered Des Raj weights."
            )
        sample_weight = sketch_res.self_normalized_weights
    else:
        sample_weight = sketch_res.equal_weights

    km = KMeans(n_clusters=n_clusters, n_init=n_init, random_state=seed)
    km.fit(Xs, sample_weight=sample_weight)
    sketch_labels = km.labels_.astype(np.int64)
    centers = km.cluster_centers_

    if assign == "direct":
        cohort_labels = km.predict(X).astype(np.int64)
    elif assign == "1nn":
        nn = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(Xs)
        nearest = nn.kneighbors(X, return_distance=False).ravel()
        cohort_labels = sketch_labels[nearest]
    else:
        raise ValueError("assign must be 'direct' or '1nn'.")
    return cohort_labels, sketch_labels, centers


def knn_transfer(
    X_ref: np.ndarray,
    y_ref: Sequence,
    X_query: np.ndarray,
    sketch_res: SketchResult,
    n_neighbors: int = 1,
    use_des_raj: bool = False,
) -> np.ndarray:
    """Reference-to-query k-NN annotation transfer from sketched prototypes.

    Note: By Proposition C.1(i), 1-NN predictions are strictly invariant to positive
    per-prototype weights on a fixed support under deterministic tie breaking.
    """
    X_ref = np.asarray(X_ref, dtype=np.float64)
    X_query = np.asarray(X_query, dtype=np.float64)
    y_arr = np.asarray(y_ref)
    Xs = X_ref[sketch_res.indices]
    ys = y_arr[sketch_res.indices]

    classes, y_enc = np.unique(ys, return_inverse=True)
    k_eff = min(n_neighbors, len(Xs))
    nn = NearestNeighbors(n_neighbors=k_eff, metric="euclidean").fit(Xs)
    nbr_idx = nn.kneighbors(X_query, return_distance=False)

    if k_eff == 1:
        return classes[y_enc[nbr_idx[:, 0]]]

    w = sketch_res.self_normalized_weights if use_des_raj else sketch_res.equal_weights
    votes = np.zeros((len(X_query), len(classes)), dtype=np.float64)
    for r in range(k_eff):
        np.add.at(votes, (np.arange(len(X_query)), y_enc[nbr_idx[:, r]]), w[nbr_idx[:, r]])
    return classes[np.argmax(votes, axis=1)]


def weighted_ridge_transfer(
    X_ref: np.ndarray,
    y_ref: Sequence,
    X_query: np.ndarray,
    sketch_res: SketchResult,
    use_des_raj: bool = True,
    lam: Optional[float] = None,
) -> np.ndarray:
    """Weighted regularized linear ridge classifier fitted on sketched cells."""
    X_ref = np.asarray(X_ref, dtype=np.float64)
    X_query = np.asarray(X_query, dtype=np.float64)
    y_arr = np.asarray(y_ref)

    n = len(X_ref)
    X_aug = np.column_stack([X_ref, np.ones(n, dtype=np.float64)])
    Z_aug = np.column_stack([X_query, np.ones(len(X_query), dtype=np.float64)])
    d_aug = X_aug.shape[1]

    if lam is None:
        G_full = (X_ref.T @ X_ref) / float(n)
        eigs = np.linalg.eigvalsh(G_full)
        pos = eigs[eigs > 0]
        lam_val = float(np.median(pos)) if len(pos) > 0 else 1e-6
    else:
        lam_val = float(lam)

    reg = np.diag(np.append(np.full(d_aug - 1, lam_val), 1e-6 * lam_val))
    classes = np.unique(y_arr)
    ys = y_arr[sketch_res.indices]
    col_map = {c: idx for idx, c in enumerate(classes)}
    Y_sk = np.zeros((len(ys), len(classes)), dtype=np.float64)
    for row_i, lbl in enumerate(ys):
        Y_sk[row_i, col_map[lbl]] = 1.0

    w = sketch_res.unbiased_weights if use_des_raj else sketch_res.equal_weights
    Xs = X_aug[sketch_res.indices]
    Xw = Xs.T * w
    theta = np.linalg.solve(Xw @ Xs + reg, Xw @ Y_sk)
    scores = Z_aug @ theta
    return classes[np.argmax(scores, axis=1)]


def kish_welch_markers(
    X_expr_sketch: np.ndarray,
    y_sketch: Sequence,
    weights: Optional[np.ndarray] = None,
    top_n: int = 25,
    gene_names: Optional[Sequence[str]] = None,
) -> Dict[Any, List[Any]]:
    """One-versus-rest Kish-n_eff-weighted Welch marker-gene ranking (Eq. 3, Section 2.3)."""
    X_sk = np.asarray(X_expr_sketch, dtype=np.float64)
    m, n_genes = X_sk.shape
    y_sk = np.asarray(y_sketch)
    if weights is None:
        w = np.full(m, 1.0 / float(m), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / float(w.sum())

    genes = np.asarray(gene_names) if gene_names is not None else np.arange(n_genes)
    markers: Dict[Any, List[Any]] = {}

    for cls in np.unique(y_sk):
        mask1 = y_sk == cls
        mask0 = ~mask1
        if mask1.sum() < 2 or mask0.sum() < 2:
            markers[cls] = []
            continue
        w1, w0 = w[mask1], w[mask0]
        p1, p0 = float(w1.sum()), float(w0.sum())
        if p1 <= 1e-12 or p0 <= 1e-12:
            markers[cls] = []
            continue

        w1_n, w0_n = w1 / p1, w0 / p0
        X1, X0 = X_sk[mask1], X_sk[mask0]
        mu1 = w1_n @ X1
        mu0 = w0_n @ X0
        var1 = np.maximum(0.0, (w1_n @ (X1 ** 2)) - mu1 ** 2)
        var0 = np.maximum(0.0, (w0_n @ (X0 ** 2)) - mu0 ** 2)

        neff1 = max(1.05, (p1 ** 2) / max(float((w1 ** 2).sum()), 1e-18))
        neff0 = max(1.05, (p0 ** 2) / max(float((w0 ** 2).sum()), 1e-18))
        if neff1 > 1.05:
            var1 = var1 * (neff1 / (neff1 - 1.0))
        if neff0 > 1.05:
            var0 = var0 * (neff0 / (neff0 - 1.0))

        t_stat = (mu1 - mu0) / (np.sqrt(var1 / neff1 + var0 / neff0) + 1e-9)
        k = min(top_n, n_genes)
        top_idx = np.argpartition(-t_stat, k - 1)[:k]
        top_idx = top_idx[np.argsort(-t_stat[top_idx], kind="mergesort")]
        markers[cls] = genes[top_idx].tolist()

    return markers
