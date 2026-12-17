"""Unit tests for `scsketch` estimators, samplers, downstream interfaces, and Ville certificates."""
import itertools
import numpy as np
import pytest

from scsketch import (
    des_raj_weights,
    kish_welch_markers,
    knn_transfer,
    ridge_leverage_scores,
    sketch,
    sketch_adata,
    ville_certify_ridge,
    weighted_kmeans,
    weighted_ridge_transfer,
    whitened_gram_error,
)


def test_five_cell_walkthrough_exact_unbiasedness_and_hh_dominance():
    """Verify exact finite-population unbiasedness E[W_i^DR] = 1/n and MSE < HH (Section 2.3 & Theorem 3.1)."""
    p = np.array([0.38, 0.27, 0.18, 0.11, 0.06], dtype=np.float64)
    n, m = 5, 3

    # Verify exact numerical values from Section 2.3 worked walkthrough I_{1:3} = (0, 3, 1) [1-indexed (1, 4, 2)]
    path_idx = np.array([0, 3, 1], dtype=np.int64)
    w_single = des_raj_weights(p[path_idx], n_population=n, p_all=p, selected_idx=path_idx)
    np.testing.assert_allclose(w_single, [0.30877193, 0.44242424, 0.12592593], rtol=1e-5)

    # Enumerate all 5 * 4 * 3 = 60 sequential PPSWOR paths
    expected_w = np.zeros(n, dtype=np.float64)
    target_a = np.array([1.5, -0.8, 2.3, 6.0, -4.1], dtype=np.float64)
    true_mean = float(target_a.mean())
    mse_dr = 0.0
    total_prob = 0.0

    for seq in itertools.permutations(range(n), m):
        seq_arr = np.array(seq, dtype=np.int64)
        r1 = 1.0
        r2 = 1.0 - p[seq[0]]
        r3 = r2 - p[seq[1]]
        prob = p[seq[0]] * (p[seq[1]] / r2) * (p[seq[2]] / r3)
        total_prob += prob

        w_path = des_raj_weights(p[seq_arr], n_population=n, p_all=p, selected_idx=seq_arr)
        w_full = np.zeros(n, dtype=np.float64)
        w_full[seq_arr] = w_path
        expected_w += prob * w_full
        est = float(w_full @ target_a)
        mse_dr += prob * ((est - true_mean) ** 2)

    assert abs(total_prob - 1.0) < 1e-12
    np.testing.assert_allclose(expected_w, np.full(n, 1.0 / n), atol=1e-13)

    # Analytical MSE of m = 3 i.i.d. Hansen-Hurwitz draws: (1/m) * sum_i p_i (a_i / (n p_i) - mu)^2
    f_vals = target_a / (n * p)
    mse_hh = float(np.sum(p * ((f_vals - true_mean) ** 2)) / m)
    assert mse_dr < mse_hh


@pytest.mark.parametrize(
    "method,expected_class",
    [
        ("uniform", "P"),
        ("rls", "P"),
        ("seurat_v5", "P"),
        ("coreset", "P"),
        ("coreset_fl", "P"),
        ("rpfps", "D"),
        ("kernel_herding", "D"),
    ],
)
def test_native_samplers_shapes_and_invariants(method, expected_class):
    rng = np.random.default_rng(7)
    X = rng.normal(size=(400, 15))
    res = sketch(X, m=40, method=method, seed=11)

    assert len(res.indices) == 40
    assert len(np.unique(res.indices)) == 40
    assert res.law_class == expected_class
    np.testing.assert_allclose(res.equal_weights.sum(), 1.0)
    np.testing.assert_allclose(res.self_normalized_weights.sum(), 1.0)

    if method in {"rls", "seurat_v5", "coreset", "coreset_fl"}:
        assert res.des_raj_weights is not None
        assert np.all(res.des_raj_weights > 0)
        assert res.proposal_p is not None
        np.testing.assert_allclose(res.proposal_p.sum(), 1.0)
    else:
        assert res.des_raj_weights is None


def test_downstream_gram_clustering_transfer_and_de():
    rng = np.random.default_rng(123)
    X = np.vstack([
        rng.normal(loc=-2.0, scale=0.6, size=(500, 12)),
        rng.normal(loc=+2.0, scale=0.6, size=(500, 12)),
        rng.normal(loc=+9.0, scale=0.4, size=(25, 12)),
    ])
    y = np.array([0] * 500 + [1] * 500 + [2] * 25)
    X_expr = np.abs(rng.normal(size=(1025, 60)))
    X_expr[y == 2, :5] += 5.0

    res = sketch(X, m=120, method="rls", alpha=0.9, seed=3)
    err_raw = whitened_gram_error(X, res.indices, res.equal_weights)
    err_dr = whitened_gram_error(X, res.indices, res.des_raj_weights)
    assert err_dr < err_raw

    c_dir, sk_lbl, centers = weighted_kmeans(X, res, n_clusters=3, use_des_raj=True, assign="direct", seed=0)
    c_1nn, _, _ = weighted_kmeans(X, res, n_clusters=3, use_des_raj=True, assign="1nn", seed=0)
    assert c_dir.shape == (1025,) and c_1nn.shape == (1025,) and sk_lbl.shape == (120,) and centers.shape == (3, 12)

    # 1-NN transfer invariance to positive weights (Proposition C.1(i))
    q_idx = np.setdiff1d(np.arange(1025), res.indices)[:80]
    p_1nn_eq = knn_transfer(X, y, X[q_idx], res, n_neighbors=1, use_des_raj=False)
    p_1nn_dr = knn_transfer(X, y, X[q_idx], res, n_neighbors=1, use_des_raj=True)
    np.testing.assert_array_equal(p_1nn_eq, p_1nn_dr)

    p_ridge = weighted_ridge_transfer(X, y, X[q_idx], res, use_des_raj=True)
    assert p_ridge.shape == (80,)

    genes = [f"G{i}" for i in range(60)]
    markers = kish_welch_markers(X_expr[res.indices], y[res.indices], weights=res.des_raj_weights, top_n=5, gene_names=genes)
    assert set(markers[2]).issubset(set(genes[:10]))


def test_ville_certificate_zero_false_certifications():
    rng = np.random.default_rng(99)
    X_ref = np.vstack([
        rng.normal(loc=-2.5, scale=0.7, size=(600, 10)),
        rng.normal(loc=+2.5, scale=0.7, size=(600, 10)),
        rng.normal(loc=+8.0, scale=0.5, size=(40, 10)),
    ])
    y_ref = np.array(["T_cell"] * 600 + ["B_cell"] * 600 + ["Plasmablast"] * 40)
    X_qry = np.vstack([
        rng.normal(loc=-2.5, scale=0.5, size=(30, 10)),
        rng.normal(loc=+2.5, scale=0.5, size=(30, 10)),
    ])

    res = sketch(X_ref, m=250, method="rls", alpha=0.9, seed=5)
    cert = ville_certify_ridge(
        X_ref=X_ref,
        y_sketch=y_ref[res.indices],
        X_query=X_qry,
        sketch_res=res,
        classes=["B_cell", "Plasmablast", "T_cell"],
        delta=0.05,
    )

    # Full-cohort ridge predictions
    n = len(X_ref)
    X_aug = np.column_stack([X_ref, np.ones(n)])
    Z_aug = np.column_stack([X_qry, np.ones(len(X_qry))])
    G_aug = (X_aug.T @ X_aug) / float(n)
    lam_aug = float(np.median(np.linalg.eigvalsh(G_aug)[np.linalg.eigvalsh(G_aug) > 0]))
    vocab = np.array(["B_cell", "Plasmablast", "T_cell"])
    Y_full = np.eye(3)[[int(np.where(vocab == c)[0][0]) for c in y_ref]]
    theta_full = np.linalg.solve(G_aug + lam_aug * np.eye(11), (X_aug.T @ Y_full) / float(n))
    full_preds = vocab[np.argmax(Z_aug @ theta_full, axis=1)]

    assert cert.certified_fraction > 0.5
    assert np.all(cert.predictions[cert.certified_mask] == full_preds[cert.certified_mask])


def test_anndata_mock_adapter():
    class MockAnnData:
        def __init__(self, X, obsm):
            self.X = X
            self.obsm = obsm
            self.obs = {}
            self.uns = {}

        def __getitem__(self, idx):
            return MockAnnData(self.X[idx], {k: v[idx] for k, v in self.obsm.items()})

        def copy(self):
            c = MockAnnData(self.X.copy(), {k: v.copy() for k, v in self.obsm.items()})
            c.obs = dict(self.obs)
            c.uns = dict(self.uns)
            return c

    rng = np.random.default_rng(1)
    adata = MockAnnData(rng.normal(size=(200, 30)), {"X_pca": rng.normal(size=(200, 10))})
    sub, res = sketch_adata(adata, m=35, method="rls", alpha=0.85, seed=2, return_result=True)
    assert sub.X.shape == (35, 30)
    assert len(sub.obs["scsketch_des_raj_weight"]) == 35
    assert sub.uns["scsketch"]["n_population"] == 200
    assert len(res.indices) == 35
