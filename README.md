# Randomized Subsampling for Single-Cell Data: From Geometric Fidelity to Statistical Guarantees

[![Paper (PDF)](https://img.shields.io/badge/Paper-PDF-B31B1B.svg)](paper/Randomized_Subsampling_for_Single_Cell.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](pyproject.toml)
[![AnnData / Scanpy](https://img.shields.io/badge/Ecosystem-Scanpy%20%7C%20AnnData-1f77b4.svg)](src/scsketch/anndata_api.py)
[![Tests](https://img.shields.io/badge/Tests-pytest-0A9EDC.svg)](tests/test_scsketch.py)

Official Python library (`scsketch`) and full reproducibility suite for:

> **Randomized Subsampling for Single-Cell Data: From Geometric Fidelity to Statistical Guarantees**  
> **Xiaoyu Li**¹, **Luke Thompson**², **Zheng Gao**¹, **Dai Shi**³, **Jiaojiao Jiang**¹, **Junbin Gao**², **Andi Han**²  
> ¹University of New South Wales &ensp; ²University of Sydney &ensp; ³University of Cambridge  
> Author contact: `xiaoyu.li2@unsw.edu.au`

<p align="center">
  <img src="assets/fig1_overview.png" width="96%" alt="The sketching triple and opposite task and tissue responses across single-cell atlases">
</p>

---

## Overview

Subsampling single-cell transcriptomic atlases to $m \ll n$ cells accelerates downstream clustering, reference-to-query annotation transfer, and differential expression (DE) marker discovery. Existing single-cell sketching tools largely optimize **geometric or spectral fidelity**—covering plaid boxes, maximizing $k$-center distances, or sampling via leverage and coreset scores—and pass the selected cells with **equal weights $1/m$** to downstream learners.

This repository decouples **cell selection** from **population measure reconstruction** and **downstream task contracts** via an explicit sketching triple $(\mathcal{L}, \mathbf{w}, \mathcal{F}_{\mathrm{task}})$:

1. **Closed-Form $O(m)$ Ordered Des Raj Reconstruction (`des_raj_weights`)**: Production `replace=False` reservoir samplers draw ordered sequences $(I_1, \dots, I_m)$ whose Horvitz–Thompson marginal inclusion probabilities $\pi_i$ lack closed forms at atlas scale. Conditioning on sequential arrival order yields closed-form $O(m)$ population-unbiased weights
   $$W_{I_t}^{\mathrm{DR}} = \frac{m - t + R_t / p_{I_t}}{m n}, \qquad R_t = 1 - \sum_{s < t} p_{I_s},$$
   which satisfy $\mathbb{E}[W_i^{\mathrm{DR}}] = 1/n$ identically and variance-dominate $m$ independent Hansen–Hurwitz draws on fixed Hilbert-space targets.
2. **Sample-Weighted Downstream Interfaces (`weighted_kmeans`, `weighted_ridge_transfer`, `kish_welch_markers`)**: Connects Ordered Des Raj weights directly to weighted Lloyd $k$-means (`direct` or `1nn` cohort assignment), weighted regularized ridge transfer, and Kish-$n_{\mathrm{eff}}$-adjusted one-versus-rest Welch marker discovery.
3. **Anytime-Valid Query-Projected Ville Certification (`ville_certify_ridge`)**: Projects candidate–rival contrasts through the unlabeled full-cohort regularized Gram inverse $\mathbf{A} = \frac{1}{n}\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I}_d$ *before* revealing labels, certifying query-level agreement with the full-reference ridge predictor at familywise error $\le \delta$ across all stopping prefixes ($69.6\%$ of $46{,}080$ in-atlas evaluations and $70.9\%$ of $42{,}899$ held-out donor queries certified at $m = 4{,}000$, with **zero** false certifications observed).
4. **Unified 13-Mechanism Benchmark & Reproducibility Suite (`reproducibility/`)**: Full verification scripts, locked 85-fold donor split registry, precomputed shard summaries across 9 primary atlases ($457{,}884$ cells), 10 external `CELLxGENE` tracks, and 2.06 million human cells (`AIDA` + `Embryo`).

---

## Installation

Install the core `scsketch` package (requires only `numpy`, `scipy`, and `scikit-learn`):

```bash
git clone https://github.com/xiaoyulics/single-cell-sketching.git
cd single-cell-sketching
pip install -e .
```

Optional extras for `AnnData`/`Scanpy` workflows, unit tests, or third-party baseline wrappers (`geosketch`, `scsampler`, `numba`):

```bash
pip install -e ".[anndata,dev]"
# Full third-party benchmark baselines:
pip install -e ".[benchmarks,dev]"
```

---

## Quickstart

### 1. `Scanpy` / `AnnData` Integration (3 Lines)

```python
import scanpy as sc
from scsketch import sketch_adata

# Subsample m = 2,000 cells from 50-D PCA while recording O(m) Ordered Des Raj weights
adata_sub = sketch_adata(adata, m=2000, method="rls", use_rep="X_pca", alpha=0.9, seed=0)

# Per-cell reconstruction weights & draw provenance are stored directly on adata_sub.obs:
#   adata_sub.obs["scsketch_des_raj_weight"]  -> population-unbiased W_i^DR (E[W_i^DR] = 1/n)
#   adata_sub.obs["scsketch_norm_weight"]     -> unit-sum weights for sample_weight learners
#   adata_sub.obs["scsketch_rank"]            -> sequential arrival order 1..m
```

### 2. Weighted Clustering, Marker Discovery & Anytime Ville Certification (`NumPy`)

```python
from scsketch import (
    sketch,
    whitened_gram_error,
    weighted_kmeans,
    kish_welch_markers,
    ville_certify_ridge,
)

# 1. Draw m = 1,000 distinct cells via regularized Ridge Leverage Scores (alpha = 0.9)
res = sketch(X_ref_pca, m=1000, method="rls", alpha=0.9, seed=0)

# 2. Check whitened Gram operator-norm error: equal 1/m vs. Ordered Des Raj weights
print("Raw Gram error :", whitened_gram_error(X_ref_pca, res.indices, res.equal_weights))
print("DR  Gram error :", whitened_gram_error(X_ref_pca, res.indices, res.des_raj_weights))

# 3. Sample-weighted Lloyd k-means (restores bulk-lineage center allocation)
cohort_clusters, sketch_clusters, centers = weighted_kmeans(
    X_ref_pca, res, n_clusters=18, use_des_raj=True, assign="direct", seed=0
)

# 4. Kish-n_eff-weighted one-versus-rest Welch DE marker ranking on log-normalized counts
top_markers = kish_welch_markers(
    X_expr[res.indices], y_ref[res.indices], weights=res.des_raj_weights, top_n=25, gene_names=gene_names
)

# 5. Anytime-valid query-projected Ville certificate (uses ONLY the m sketched labels!)
cert = ville_certify_ridge(
    X_ref=X_ref_pca,
    y_sketch=y_ref[res.indices],
    X_query=X_query_pca,
    sketch_res=res,
    delta=0.05,
)
print(f"Certified {100 * cert.certified_fraction:.1f}% of queries at FWER <= 0.05")
```

Run the self-contained 5-second demonstration script directly:

```bash
python examples/quickstart_demo.py
```

---

## Practitioner Decision Guide

Match the selection proposal $\mathcal{L}$ and reconstruction measure $\mathbf{w}$ to your **downstream estimand** and **consumer weighting interface**:

| Downstream Task | Consumer Interface | Recommended Selection Law $\mathcal{L}$ | Weighting $\mathbf{w}$ | Operational Note |
|---|---|---|---|---|
| **Unsupervised Clustering** | Accepts `sample_weight` (weighted $k$-means) | `rls` ($\alpha \in [0.75, 1]$) or `coreset_fl` | **Ordered Des Raj** $W^{\mathrm{DR}}$ | Counteracts peripheral center drift; compare raw vs. weighted fits under a shared assignment rule |
| **Unsupervised Clustering** | Unweighted only (kNN graph + Leiden) | `uniform`, `kernel_herding`, or `rls` ($\alpha \le 0.25$) | Equal $1/m$ | Standard Leiden graphs do not absorb survey weights natively; limit leverage tilt at the source |
| **Supervised Label Transfer** | $1$-NN / $5$-NN / Weighted Ridge | `rls` ($\alpha \in [0.75, 1]$) or `coreset` | Equal ($1$-NN) / **$W^{\mathrm{DR}}$** (Ridge) | $1$-NN is invariant to $\mathbf{w} > 0$; `rls` and `coreset` suppress rare absence while controlling incoming spillover |
| **Certified Ridge Transfer** | Sequential label revelation ($m \ll n$) | `rls` ($\alpha = 0.9$) | **$W^{\mathrm{DR}}$** + `ville_certify_ridge` | Archive $(I_{1:m}, p_{I_{1:m}}, W_{1:m}^{\mathrm{DR}})$ ($24m$ bytes); anytime FWER $\le \delta$ across all stopping budgets |
| **Marker-Gene Ranking (DE)** | Rare cell types ($f_c < 2\%$) | `coreset`, `rls`, or `geosketch` | Shared mask + two-sided check | Gains primarily reflect rare-contrast availability ($\ge 2$ cells per side) |
| **Marker-Gene Ranking (DE)** | Common / multi-lineage balance | `uniform` ($m \ge 2{,}000$) or `rls` ($\alpha = 0.5$) + `kish_welch_markers` | **Kish-$n_{\mathrm{eff}}$ $W^{\mathrm{DR}}$** | Kish effective sample size $n_{\mathrm{eff}}$ improves common-type top-25 Welch overlap on unequal draws |

---

## Supported Subsampling Mechanisms

| Family | Method (`method=`) | Algorithmic Time ($n \times d$) | Law Class | Admits Exact $W^{\mathrm{DR}}$? |
|---|---|---|:---:|:---:|
| **I. Uniform & MMD** | `uniform` | $O(n)$ init / $O(m)$ draw | **P** | $1/m$ already unbiased |
| **I. Uniform & MMD** | `kernel_herding` | $O(D_{\mathrm{rff}}\,n(d + m))$ | **D** | No (deterministic FW) |
| **II. Geometric Covering** | `geosketch` | $O(T_{\mathrm{gs}}\,nd\log n)$ | **B** | No (box-restricted, order lost) |
| **II. Geometric Covering** | `rpfps` | $O(ndr + nmr)$ | **D** | No (greedy argmax post-seed) |
| **II. Geometric Covering** | `hopper` | $O(nmd)$ | **D** | No (greedy $k$-center post-seed) |
| **II. Geometric Covering** | `treehopper` | $O(nd\log B_{\mathrm{tree}} + nmd / B_{\mathrm{tree}})$ | **D** | No (greedy leaf Hopper) |
| **II. Geometric Covering** | `scsampler_b1` / `scsampler_b16` | $O(nd + nmd / B)$ | **D** | No (greedy $r^{-4d}$ potential) |
| **III. RandNLA Leverage** | `rls` | $O(nd^2 + n + m\log m)$ | **P** | **Yes** ($O(m)$ closed form) |
| **III. RandNLA Leverage** | `seurat_v5` | $O(nd + sd^2 + ndr + n + m\log m)$ | **P** | **Yes** ($O(m)$ closed form) |
| **IV. Sensitivity Coreset** | `coreset` (guarded) | $O(ndb + n + m\log m)$ | **P** | **Yes** ($O(m)$ closed form) |
| **IV. Sensitivity Coreset** | `coreset_fl` | $O(nd^2 + ndb + n + m\log m)$ | **P** | **Yes** ($O(m)$ closed form) |

*(An additional source-label-aware `scValue` wrapper is included in `reproducibility/katana_suite/` as a quarantined oracle reference stratum.)*

---

## Reproducing Paper Theorems, Tables & Multi-Scale Experiments

### 1. Run Unit Tests & Mathematical Theorem Verification (No Data Download Needed)

```bash
# Run unit tests for Ordered Des Raj unbiasedness, samplers, downstream learners, and Ville certificates
pytest

# Numerically verify all main theorems and finite-sample identities (Theorems 3.1-3.6 & Propositions C.1-C.3)
python reproducibility/verify_v5_all_theorems.py
```

### 2. Regenerate All 12 Manuscript LaTeX Tables From Precomputed Benchmark Shards

All 102 shard outputs across the 9 primary atlases ($457{,}884$ cells), 85 held-out donor folds ($65$ biological clusters), 10 external `CELLxGENE` tracks, and 2.06 million human cells (`AIDA` + `Embryo`) are archived in `reproducibility/katana_results/`:

```bash
cd reproducibility
python reduce_katana_results.py
# Writes all 12 LaTeX summary tables into reproducibility/monograph/tables/
```

### 3. Re-Run Full Benchmarks From Public Raw-Count Single-Cell Releases

All eleven primary, external, and million-cell cohorts are public de-identified datasets from `CELLxGENE` and `GEO` (`GSE132042`, `GSE169047`; asset UUIDs and SHA-256 manifests in `reproducibility/manifests/`):

```bash
export SCSKETCH_DATA_DIR=/path/to/sc_sketch_data

# 1. Set up pinned benchmark virtual environment (numpy 1.26.4, scanpy 1.10.4, geosketch 1.3, scsampler 1.0.2, etc.)
bash reproducibility/katana_setup_venv.sh

# 2. Download public CELLxGENE / GEO .h5ad raw-count assets
python reproducibility/katana_download_assets.py

# 3. Execute multi-atlas, 85-fold LODO, external cross-atlas, and million-cell workers
python reproducibility/katana_suite/katana_atlas_worker.py --atlas_idx 0 --root_dir "$SCSKETCH_DATA_DIR"
python reproducibility/katana_suite/katana_strict_lodo_hvg.py --fold_idx 0 --root_dir "$SCSKETCH_DATA_DIR"
python reproducibility/katana_suite/katana_turbo_1m.py --cohort aida --root_dir "$SCSKETCH_DATA_DIR"
```

---

## Repository Structure

```text
single-cell-sketching/
├── src/scsketch/                      # Installable Python package
│   ├── samplers.py                    # 12 label-free samplers + O(m) Ordered Des Raj weights
│   ├── downstream.py                  # Weighted k-means, weighted ridge, k-NN, Kish-n_eff Welch DE
│   ├── certificates.py                # Pre-label query-projected Ville agreement certificates
│   └── anndata_api.py                 # Scanpy / AnnData `sketch_adata` wrapper
├── examples/quickstart_demo.py        # Self-contained runnable demo
├── tests/test_scsketch.py             # Automated pytest suite
├── assets/fig1_overview.png           # Architectural overview plate
└── reproducibility/                   # Paper theorem verifier, shard results, workers & figure scripts
    ├── verify_v5_all_theorems.py      # Standalone numerical checks for all theorems
    ├── reduce_katana_results.py       # Shard-validated table reduction pipeline
    ├── build_nature_plates_124.py     # Figure builders (Figs. 1, 2, 4)
    ├── build_nature_plates_356789.py  # Figure builders (Figs. 3, 5, 6, 7, 8, 9)
    ├── audit_lodo_registry.tsv        # 85-fold donor / developmental-unit split registry
    ├── manifests/                     # Public dataset UUIDs and checksum manifests
    ├── katana_results/                # Precomputed CSV/JSON benchmark outputs
    └── katana_suite/                  # Multi-atlas, LODO, cross-atlas & million-cell workers + PBS templates
```

---

## Citation

If you find `scsketch` or our theoretical and empirical analyses useful in your research, please cite:

```bibtex
@article{li2026randomized,
  title   = {Randomized Subsampling for Single-Cell Data: From Geometric Fidelity to Statistical Guarantees},
  author  = {Li, Xiaoyu and Thompson, Luke and Gao, Zheng and Shi, Dai and Jiang, Jiaojiao and Gao, Junbin and Han, Andi},
  journal = {To appear in arXiv},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE).
