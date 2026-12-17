"""Drop-in AnnData / Scanpy interface for single-cell sketching and reweighting."""
from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np

from .samplers import SketchResult, sketch


def sketch_adata(
    adata,
    m: int,
    method: str = "rls",
    use_rep: Optional[str] = "X_pca",
    alpha: float = 1.0,
    seed: int = 0,
    return_result: bool = False,
    **kwargs,
) -> Union[object, Tuple[object, SketchResult]]:
    """Subsample an `AnnData` object while recording Ordered Des Raj reconstruction weights.

    Parameters
    ----------
    adata : anndata.AnnData
        Full reference single-cell dataset of shape (n_obs, n_vars).
    m : int
        Target sketch size (1 <= m <= adata.n_obs).
    method : str
        Subsampling mechanism (default 'rls'; see `scsketch.sketch` for all 12 methods).
    use_rep : Optional[str]
        Key in `adata.obsm` providing the d-dimensional cell embedding (default 'X_pca').
        If None or absent, falls back to dense `adata.X`.
    alpha : float
        Uniform-leverage shrinkage in [0, 1] for 'rls' (default 1.0; candidate multi-task
        range [0.75, 0.90] caps weight dispersion).
    seed : int
        Random seed.
    return_result : bool
        If True, returns `(adata_sketch, SketchResult)`; otherwise returns `adata_sketch`.

    Returns
    -------
    adata_sketch : anndata.AnnData
        Subsampled AnnData of shape (m, n_vars) ordered by sequential draw arrival, with:
          - `obs['scsketch_rank']` : 1..m sequential draw order
          - `obs['scsketch_equal_weight']` : raw equal weight 1/m
          - `obs['scsketch_des_raj_weight']` : exact O(m) Ordered Des Raj weight (NaN if N/A)
          - `obs['scsketch_unbiased_weight']` : matched population weight
          - `obs['scsketch_norm_weight']` : unit-sum normalized weight for `sample_weight` learners
          - `uns['scsketch']` : compact archival dictionary (method, n_population, m, alpha, seed)
    """
    if use_rep is not None and hasattr(adata, "obsm") and use_rep in adata.obsm:
        X = np.asarray(adata.obsm[use_rep], dtype=np.float64)
    else:
        raw_x = adata.X
        X = raw_x.toarray() if hasattr(raw_x, "toarray") else np.asarray(raw_x, dtype=np.float64)

    res = sketch(X, m=m, method=method, seed=seed, alpha=alpha, **kwargs)
    adata_sub = adata[res.indices].copy()
    adata_sub.obs["scsketch_rank"] = np.arange(1, m + 1, dtype=np.int64)
    adata_sub.obs["scsketch_equal_weight"] = res.equal_weights
    adata_sub.obs["scsketch_des_raj_weight"] = (
        res.des_raj_weights if res.des_raj_weights is not None else np.full(m, np.nan)
    )
    adata_sub.obs["scsketch_unbiased_weight"] = res.unbiased_weights
    adata_sub.obs["scsketch_norm_weight"] = res.self_normalized_weights
    if res.proposal_p is not None:
        adata_sub.obs["scsketch_proposal_p"] = res.proposal_p[res.indices]

    adata_sub.uns["scsketch"] = {
        "method": res.method,
        "law_class": res.law_class,
        "n_population": int(res.n_population),
        "m": int(m),
        "alpha": float(alpha),
        "seed": int(seed),
        "elapsed_sec": float(res.elapsed_sec),
        "indices": res.indices.copy(),
    }
    if return_result:
        return adata_sub, res
    return adata_sub
