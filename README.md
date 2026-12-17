<p align="center">
  <img src="assets/scsketch.png" width="100%" alt="scsketch — Single-cell subsampling in Python. An illustrated point cloud highlights selected cells.">
</p>

<p align="center">
  <a href="paper/Randomized_Subsampling_for_Single_Cell.pdf"><strong>Paper&nbsp;(PDF)</strong></a> &emsp;
  <a href="#quickstart"><strong>Quickstart</strong></a> &emsp;
  <a href="#task-guide"><strong>Task&nbsp;guide</strong></a> &emsp;
  <a href="#methods"><strong>Methods</strong></a> &emsp;
  <a href="#reproduce-the-results"><strong>Reproduce</strong></a> &emsp;
  <a href="#citation"><strong>Citation</strong></a>
</p>

<p align="center">
  <strong>Randomized Subsampling for Single-Cell Data: From Geometric Fidelity to Statistical&nbsp;Guarantees</strong><br>
  Xiaoyu&nbsp;Li, Luke&nbsp;Thompson, Zheng&nbsp;Gao, Dai&nbsp;Shi, Jiaojiao&nbsp;Jiang, Junbin&nbsp;Gao, Andi&nbsp;Han
</p>

**scsketch** draws a small sample from a single-cell atlas and records the draw order and cell weights. Reuse the same sample for clustering, cell-type annotation and marker discovery.

## What changes when you reweight the same cells?

We fit k-means twice on each ridge leverage score (RLS) sample. Switching from equal weights to **Ordered Des Raj** weights raised the adjusted Rand index in mouse bone marrow and lowered it in human lung.

<p align="center">
<picture>
  <source media="(max-width: 650px)" srcset="assets/ari-by-tissue-mobile.svg">
  <img src="assets/ari-by-tissue.svg" width="100%" alt="Equal to Ordered Des Raj weights. Mean adjusted Rand index rose from 0.273 to 0.455 in mouse bone marrow and fell from 0.714 to 0.523 in human lung.">
</picture>
</p>

[Table 4](paper/Randomized_Subsampling_for_Single_Cell.pdf) · Mean over five sketch sizes (250–4,000 cells) and ten seeds per size, with nearest-center assignment.

<details>
<summary><strong>Figure 1</strong> · How selection, weighting and the downstream task interact</summary>

![Figure 1. A mouse bone marrow sketch illustrates the sampling law, cell weights and task. Panels compare clustering and rare-type transfer across tissues.](assets/fig1_overview.png)

In this 500-cell sketch, rare populations make up 93 of the draws (18.6%) but only 5.1% of the original bone marrow atlas. Giving every sampled cell the same weight carries that enrichment into a weighted mean. For 1-nearest-neighbor transfer, changing positive weights leaves the nearest prototype unchanged.

</details>

## Quickstart

### Installation

The core package requires [Python 3.9+](pyproject.toml), NumPy, SciPy and scikit-learn. The [demo](examples/quickstart_demo.py) generates its own data.

```bash
git clone https://github.com/xiaoyulics/single-cell-sketching.git
cd single-cell-sketching
python -m pip install -e .
python examples/quickstart_demo.py
```

The demo draws **800 of 9,584** synthetic reference cells. It compares rare-state prevalence, Gram matrix error and clustering, then checks which of 256 query predictions it can certify.

### AnnData and Scanpy

Install the optional dependencies with `python -m pip install -e ".[anndata]"`. Start with an `adata` object containing at least 2,000 cells and a PCA embedding.

```python
from scsketch import sketch_adata

assert "X_pca" in adata.obsm
subset, draw = sketch_adata(
    adata, m=2_000, method="rls",
    use_rep="X_pca", alpha=0.9,
    seed=0, return_result=True,
)
print(subset.shape)
```

The [adapter](src/scsketch/anndata_api.py) records draw order in `subset.obs["scsketch_rank"]`. Without the PCA embedding, it converts sparse `adata.X` to a dense array.

- **Fitting a model** · Use `scsketch_norm_weight` when the learner expects weights summing to one.
- **Estimating a mean** · Use `scsketch_des_raj_weight` for an unbiased estimate of a fixed population mean.

<details>
<summary><strong>NumPy</strong> · Compare equal and weighted fits on a single draw</summary>

Run this example with the core package. Replace `X` with your own dense cells-by-features matrix to use real data.

```python
from sklearn.datasets import make_blobs
from scsketch import sketch, weighted_kmeans, whitened_gram_error

X, _ = make_blobs(n_samples=5_000, centers=4, n_features=20, random_state=7)
draw = sketch(X, m=500, method="rls", alpha=0.9, seed=0)

for use_dr in (False, True):
    weights = draw.des_raj_weights if use_dr else draw.equal_weights
    error = whitened_gram_error(X, draw.indices, weights)
    clusters, _, centers = weighted_kmeans(
        X, draw, n_clusters=4, use_des_raj=use_dr, assign="direct", seed=0
    )
    print(use_dr, round(error, 4), clusters.shape)
```

`clusters` contains a label for every cell in `X`. Set `assign="1nn"` to give each cell the cluster label of its nearest sampled neighbor.

</details>

<details>
<summary><strong>Marker genes</strong> · Rank one cell type against the rest</summary>

Use the AnnData subset above with log-normalized expression in `subset.X` and cell-type labels in `subset.obs["cell_type"]`. The example converts only the sampled expression matrix to dense format.

```python
from scipy.sparse import issparse
from scsketch import kish_welch_markers

expr = subset.X.toarray() if issparse(subset.X) else subset.X
markers = kish_welch_markers(
    expr, subset.obs["cell_type"].to_numpy(),
    weights=subset.obs["scsketch_des_raj_weight"].to_numpy(),
    top_n=25, gene_names=subset.var_names,
)
```

The [marker routine](src/scsketch/downstream.py) uses Kish effective sample sizes in a weighted Welch statistic. Check that each contrast has enough cells on both sides before interpreting a ranking.

</details>

<details>
<summary><strong>Ridge transfer</strong> · Certify agreement using only the sampled labels</summary>

Fix the full class vocabulary and query set before revealing labels. This self-contained example keeps 100 queries separate from the reference cohort.

```python
from sklearn.datasets import make_blobs
from scsketch import sketch, ville_certify_ridge

X, y = make_blobs(n_samples=3_100, centers=4, n_features=20, random_state=7)
X_ref, X_query = X[:3_000], X[3_000:]
draw = sketch(X_ref, m=500, method="rls", alpha=0.9, seed=0)
cert = ville_certify_ridge(
    X_ref=X_ref, y_sketch=y[draw.indices], X_query=X_query,
    sketch_res=draw, classes=[0, 1, 2, 3], delta=0.05,
)
print(f"{cert.certified_fraction:.1%} certified")
```

The [Ville test](src/scsketch/certificates.py) checks whether each prediction agrees with the full-reference ridge classifier. It still needs all reference features and the full proposal vector. Theorem 3.6 controls the probability of any false certificate across stopping times for the specified family. A certified prediction can still differ from the true biological label.

</details>

## Task guide

Choose a sampler based on how the [downstream analysis](src/scsketch/downstream.py) uses cell weights. The settings below are starting points from [Figure 10](paper/Randomized_Subsampling_for_Single_Cell.pdf). For RLS, `alpha=0` gives uniform sampling and `alpha=1` uses the full leverage scores.

| Task | Try first | What to check |
| :--- | :--- | :--- |
| **Weighted k-means** | `rls` (α = 0.75–1) or `coreset_fl` | Compare equal and Ordered Des Raj weights with the same assignment rule. |
| **Leiden** | Uniform, kernel herding or `rls` (α ≤ 0.25) | If the analysis ignores weights, compare against uniform sampling. |
| **Label transfer** | `rls` (α = 0.75–1) or `coreset` | Check rare-type coverage and false positives for 1-NN. Test weighted votes for 5-NN and weighted fits for ridge. |
| **Ridge audit** | `rls` (α = 0.9) | Save draw order, proposal probabilities and reference features for the Ville test. |
| **Rare markers** (<2%) | `coreset`, `rls` or `geosketch` | Compare the same eligible contrasts, with at least two cells on each side. |
| **Common markers** | `uniform` (m ≥ 2,000) or `rls` (α = 0.5) | Compare equal and weighted Welch rankings on the RLS sample. |

## Methods

[`sketch`](src/scsketch/samplers.py) provides **12 label-free samplers**. The paper also evaluates [scValue](reproducibility/katana_suite/katana_atlas_worker.py) separately because it sees source labels during selection.

<details>
<summary><strong>Sampler reference</strong> · Method names, selection laws and running times</summary>

**P** gives every remaining cell positive probability at each draw. **B** restricts the draw to a box. **D** follows a deterministic path once the initial randomness is fixed. Ordered Des Raj weights apply to successive P draws without replacement. For uniform draws, equal weights are already unbiased.

| Method | Law | Time for a dense matrix | Weights |
| :--- | :---: | :--- | :--- |
| `uniform` | P | $O(n)$ setup, $O(m)$ draw | Equal |
| `rls` | P | $O(nd^2+T)$ | Equal or DR |
| `seurat_v5` | P | $O(nd+sd^2+ndr+T)$ | Equal or DR |
| `coreset` | P | $O(ndb+T)$ | Equal or DR |
| `coreset_fl` | P | $O(nd^2+ndb+T)$ | Equal or DR |
| `geosketch` | B | $O(T_{gs}nd\log n)$ | Equal |
| `kernel_herding` | D | $O(Dn(d+m))$ | Equal |
| `rpfps` | D | $O(ndr+nmr)$ | Equal |
| `hopper` | D | $O(nmd)$ | Equal |
| `treehopper` | D | $O(nd\log B+nmd/B)$ | Equal |
| `scsampler_b1`, `scsampler_b16` | D | $O(nd+nmd/B)$ | Equal |
| scValue (benchmark only) | Labels | $O(n_{tree}f_{try}n\log n)$ | Equal |

[Table 1](paper/Randomized_Subsampling_for_Single_Cell.pdf) uses $n$ cells, $d$ features and $m$ draws, with $n \ge d$ and $T=n+m\log m$. Here $r$ is the projection dimension, $s$ the sketch row count, $b$ the pilot center count, $D$ the number of Fourier features, $B$ the number of leaves or shards and $T_{gs}$ the GeoSketch iteration count. For scValue, $n_{tree}$ counts trees and $f_{try}$ counts features tried per split.

Install GeoSketch and scSampler via `python -m pip install -e ".[benchmarks]"`. Hopper and Treehopper also require [treehopper](https://github.com/bendemeo/hopper).

</details>

<details>
<summary><strong>Ordered Des Raj weights</strong> · Recover a population mean from the draw order</summary>

Let $I_t$ be the cell drawn at step $t$ and $p_i$ its original proposal probability. The remaining probability mass before the draw is $R_t$. The [implementation](src/scsketch/samplers.py) computes all weights in $O(m)$ time.

$$
R_t = 1 - \sum_{s<t}p_{I_s}, \qquad
W_{I_t}^{\mathrm{DR}} = \frac{m-t+R_t/p_{I_t}}{mn}.
$$

For cells outside the sketch, set $W_i^{\mathrm{DR}}=0$. Then $\mathbb{E}[W_i^{\mathrm{DR}}]=1/n$. For a fixed Hilbert-space target, the estimator has mean squared error no larger than the Hansen–Hurwitz estimator based on $m$ independent draws (Theorem 3.1). Clustering can still change in either direction.

To reuse the weights, save the ordered indices, their original proposal probabilities and the DR weights. These three 64-bit arrays take $24m$ bytes. Certification for new queries also requires the reference features and full proposal information.

</details>

## Reproduce the results

The [benchmark results](reproducibility/katana_results/) cover nine primary atlases (457,884 cells), 85 held-out donor folds, ten external tracks and two large datasets, AIDA and Embryo (2.06 million cells combined).

At **4,000 sampled labels**, the Ville test certified agreement with the full-reference ridge prediction on **69.6%** of in-atlas evaluations (32,071 of 46,080) and **70.9%** of held-out donor queries (30,408 of 42,899). The study observed zero false certificates in these evaluations.

### Local checks and tables

Run the [unit tests](tests/test_scsketch.py), [seven numerical checks](reproducibility/verify_v5_all_theorems.py) and [table generator](reproducibility/reduce_katana_results.py) from the repository root. You can use the bundled results without downloading any raw data.

```bash
python -m pip install -e ".[dev]" pandas
python -m pytest -q
python reproducibility/verify_v5_all_theorems.py
python reproducibility/reduce_katana_results.py
```

The last command writes 12 LaTeX tables to `reproducibility/monograph/tables/` and refreshes [`reduced_summary.json`](reproducibility/katana_results/reduced_summary.json).

<details>
<summary><strong>Raw data and cluster jobs</strong> · Katana setup and example workers</summary>

The [setup script](reproducibility/katana_setup_venv.sh) targets UNSW Katana with the `python/3.11.3` module. The [manifests](reproducibility/manifests/) identify the input datasets. Choose a directory with enough space for the raw H5AD files and use the same directory on compute nodes. The commands fetch the [Hopper revision](https://github.com/bendemeo/hopper/commit/35bc7cfbf50f6bfcedf30ad2593a1201d33998f8) required by the setup script.

```bash
export SCSKETCH_DATA_DIR="$PWD/sc_sketch_data"
assets="$SCSKETCH_DATA_DIR/assets"
mkdir -p "$assets"
cp reproducibility/manifests/datasets.tsv "$assets/"
cp reproducibility/manifests/cross_atlas_manifest.lock.json "$assets/"

rev=35bc7cfbf50f6bfcedf30ad2593a1201d33998f8
curl -fL "https://github.com/bendemeo/hopper/archive/$rev.tar.gz" \
    -o "$assets/hopper-$rev.tar.gz"
bash reproducibility/katana_setup_venv.sh
source "$SCSKETCH_DATA_DIR/venv/bin/activate"
python reproducibility/katana_download_assets.py
```

Once the [downloads](reproducibility/katana_download_assets.py) finish, run individual jobs on compute nodes. Both atlas workers take an atlas index from 0 to 8. The million-cell worker accepts `aida_1m` or `embryo_1m`.

```bash
suite=reproducibility/katana_suite
python "$suite/katana_atlas_worker.py" --atlas_idx 0
python "$suite/katana_strict_lodo_hvg.py" --atlas_idx 0
python "$suite/katana_turbo_1m.py" --tag aida_1m
```

The [PBS templates](reproducibility/katana_suite/) expect worker scripts under `$SCSKETCH_DATA_DIR/code/`. Adapt those paths before submission. The [fold registry](reproducibility/audit_lodo_registry.tsv) records the donor splits.

The scripts for [Figures 1, 2 and 4](reproducibility/build_nature_plates_124.py) and [legacy replay](reproducibility/audit_v4_replay.py) require additional `.npz` checkpoints that are absent from this repository. The table generator runs independently.

</details>

## Citation

[Paper (PDF)](paper/Randomized_Subsampling_for_Single_Cell.pdf) · [Citation metadata](CITATION.cff) · [Contact Xiaoyu Li](mailto:xiaoyu.li2@unsw.edu.au)

```bibtex
@article{li2026randomized,
  title   = {Randomized Subsampling for Single-Cell Data:
             From Geometric Fidelity to Statistical Guarantees},
  author  = {Li, Xiaoyu and Thompson, Luke and Gao, Zheng and Shi, Dai and
             Jiang, Jiaojiao and Gao, Junbin and Han, Andi},
  journal = {To appear in arXiv},
  year    = {2026}
}
```

Xiaoyu Li and Zheng Gao · University of New South Wales<br>
Luke Thompson, Jiaojiao Jiang, Junbin Gao and Andi Han · University of Sydney<br>
Dai Shi · University of Cambridge

## License

The software is available under the [MIT License](LICENSE).
