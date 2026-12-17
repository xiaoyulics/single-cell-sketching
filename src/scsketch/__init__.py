"""scsketch: Randomized Subsampling for Single-Cell Data.

From Geometric Fidelity to Statistical Guarantees:
  - 12 label-free single-cell sketching mechanisms under an explicit (Law, Measure) interface
  - Closed-form O(m) Ordered Des Raj without-replacement reconstruction weights
  - Sample-weighted downstream learners (Lloyd k-means, regularized ridge, Kish-n_eff Welch DE)
  - Anytime-valid pre-label query-projected Ville supermartingale agreement certificates
  - Native AnnData / Scanpy integration
"""
from .samplers import (
    SketchResult,
    clean_proposal,
    des_raj_weights,
    ridge_leverage_scores,
    sketch,
    successive_ppswor_draw,
)
from .downstream import (
    kish_welch_markers,
    knn_transfer,
    weighted_kmeans,
    weighted_ridge_transfer,
    whitened_gram_error,
)
from .certificates import (
    VilleCertificateResult,
    ville_certify_ridge,
)
from .anndata_api import sketch_adata

__version__ = "0.1.0"

__all__ = [
    "SketchResult",
    "VilleCertificateResult",
    "clean_proposal",
    "des_raj_weights",
    "kish_welch_markers",
    "knn_transfer",
    "ridge_leverage_scores",
    "sketch",
    "sketch_adata",
    "successive_ppswor_draw",
    "ville_certify_ridge",
    "weighted_kmeans",
    "weighted_ridge_transfer",
    "whitened_gram_error",
]
