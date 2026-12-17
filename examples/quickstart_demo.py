"""Self-contained 5-second demonstration of `scsketch`.

Illustrates:
  1. Rare-state enrichment under regularized Ridge Leverage Score (RLS) sequential sampling
  2. Whitened Gram operator recovery & cluster-partition restoration via O(m) Ordered Des Raj weights
     when high-leverage peripheral modes hijack unweighted k-means centers (Theorem 3.4)
  3. Anytime-valid pre-label query-projected Ville certification of full-reference ridge predictions
"""
import numpy as np
from sklearn.metrics import adjusted_rand_score

from scsketch import (
    sketch,
    ville_certify_ridge,
    weighted_kmeans,
    whitened_gram_error,
)


def make_synthetic_cohort(n_per_bulk: int = 3200, n_per_periph: int = 40, d: int = 50, seed: int = 42):
    """Three major abundant lineages (96% of cells) plus six 0.4% peripheral sub-states in 50 PCs."""
    rng = np.random.default_rng(seed)
    blocks_x, blocks_y_major, blocks_y_fine = [], [], []

    # Three well-separated major homeostatic lineages along PC1-PC2
    major_centers = [(-2.4, -1.2), (2.4, -1.2), (0.0, 2.6)]
    for cls_id, (cx, cy) in enumerate(major_centers):
        mu = np.zeros(d)
        mu[0], mu[1] = cx, cy
        blocks_x.append(rng.normal(0.0, 0.70, size=(n_per_bulk, d)) + mu)
        blocks_y_major.append(np.full(n_per_bulk, cls_id, dtype=int))
        blocks_y_fine.append(np.full(n_per_bulk, cls_id, dtype=int))

    # Six tiny high-leverage peripheral states along orthogonal PC axes 3..8
    for p_idx in range(6):
        mu = np.zeros(d)
        mu[2 + p_idx] = 19.0
        blocks_x.append(rng.normal(0.0, 0.35, size=(n_per_periph, d)) + mu)
        blocks_y_major.append(np.full(n_per_periph, p_idx % 3, dtype=int))
        blocks_y_fine.append(np.full(n_per_periph, 3 + p_idx, dtype=int))

    X = np.vstack(blocks_x)
    y_major = np.concatenate(blocks_y_major)
    y_fine = np.concatenate(blocks_y_fine)
    perm = rng.permutation(len(X))
    return X[perm], y_major[perm], y_fine[perm]


def main():
    X_all, y_major_all, y_fine_all = make_synthetic_cohort()
    X_query = X_all[:256]
    X_ref, y_major_ref, y_fine_ref = X_all[256:], y_major_all[256:], y_fine_all[256:]
    n = len(X_ref)
    m = 800

    res = sketch(X_ref, m=m, method="rls", alpha=0.95, seed=0)
    rare_mask_ref = y_fine_ref >= 3
    rare_mask_sk = y_fine_ref[res.indices] >= 3

    gram_raw = whitened_gram_error(X_ref, res.indices, res.equal_weights)
    gram_dr = whitened_gram_error(X_ref, res.indices, res.des_raj_weights)

    # Unweighted RLS lets peripheral modes hijack k=3 centers, coalescing abundant lineages;
    # Ordered Des Raj weights on the identical drawn cells restore major-lineage centers.
    labels_raw, _, _ = weighted_kmeans(X_ref, res, n_clusters=3, use_des_raj=False, assign="direct", n_init=10, seed=0)
    labels_dr, _, _ = weighted_kmeans(X_ref, res, n_clusters=3, use_des_raj=True, assign="direct", n_init=10, seed=0)
    ari_raw = adjusted_rand_score(y_major_ref, labels_raw)
    ari_dr = adjusted_rand_score(y_major_ref, labels_dr)

    # Full-cohort ridge oracle across all 9 fine-grained states (for auditing 0 false certifications)
    n_classes = 9
    X_aug = np.column_stack([X_ref, np.ones(n)])
    Z_aug = np.column_stack([X_query, np.ones(len(X_query))])
    G_aug = (X_aug.T @ X_aug) / float(n)
    lam_aug = float(np.median(np.linalg.eigvalsh(G_aug)[np.linalg.eigvalsh(G_aug) > 0]))
    theta_full = np.linalg.solve(
        G_aug + lam_aug * np.eye(X_aug.shape[1]),
        (X_aug.T @ np.eye(n_classes)[y_fine_ref]) / float(n),
    )
    oracle_full_preds = np.argmax(Z_aug @ theta_full, axis=1)

    cert = ville_certify_ridge(
        X_ref=X_ref,
        y_sketch=y_fine_ref[res.indices],
        X_query=X_query,
        sketch_res=res,
        classes=list(range(n_classes)),
        delta=0.05,
    )
    false_certs = int(np.sum(cert.certified_mask & (cert.predictions != oracle_full_preds)))

    print(f"Reference cohort: n = {n:,} cells, d = {X_ref.shape[1]} PCs | Sketch budget: m = {m}")
    print(f"Rare-state cohort prevalence : {100.0 * rare_mask_ref.mean():.2f}% (6 peripheral states)")
    print(f"Equal-weight sketch share    : {100.0 * rare_mask_sk.mean():.2f}% ({rare_mask_sk.sum()}/{m} drawn cells)")
    print(f"Ordered Des Raj rare mass    : {100.0 * res.self_normalized_weights[rare_mask_sk].sum():.2f}%")
    print(f"Whitened Gram operator error : raw = {gram_raw:.3f}  ->  Ordered Des Raj = {gram_dr:.3f}")
    print(f"Direct k-means clustering ARI: raw = {ari_raw:.3f}  ->  Ordered Des Raj = {ari_dr:.3f}")
    print(
        f"Anytime Ville certification  : {100.0 * cert.certified_fraction:.1f}% of {len(X_query)} queries certified "
        f"using {m}/{n} labels (false certifications = {false_certs}, FWER delta = 0.05)"
    )


if __name__ == "__main__":
    main()
