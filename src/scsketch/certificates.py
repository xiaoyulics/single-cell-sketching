"""Anytime-valid pre-label query-projected Ville supermartingale certificates (Theorem 3.6)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from .samplers import SketchResult


@dataclass
class VilleCertificateResult:
    """Output of query-projected Ville agreement certification (Algorithm 1).

    Attributes
    ----------
    predictions : np.ndarray of shape (J,)
        Candidate ridge predictions hat{a}_{j,m} on the J target queries.
    certified_mask : np.ndarray of bool, shape (J,)
        True for queries certified to agree with the full-reference ridge predictor
        at familywise error level <= delta across all stopping prefixes.
    certified_fraction : float
        Share of queries certified at the current label budget m.
    min_rival_log_wealth : np.ndarray of shape (J,)
        Minimum log-evidence log E_{j,m}^{(hat{a}_j, b)} across all rivals b != hat{a}_j.
    log_threshold : float
        Familywise Ville threshold log(J * (K - 1) * family_multiplier / delta).
    classes : np.ndarray
        Ordered class vocabulary of size K.
    """

    predictions: np.ndarray
    certified_mask: np.ndarray
    certified_fraction: float
    min_rival_log_wealth: np.ndarray
    log_threshold: float
    classes: np.ndarray


def _precompute_query_envelopes(
    X_aug: np.ndarray,
    Z_aug: np.ndarray,
    A: np.ndarray,
    p: np.ndarray,
    floor_multipliers: np.ndarray,
    block_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute unlabeled query projections P = Z A^{-1}, envelope floors, and normalizers D_j^{(gamma)}."""
    n = len(X_aug)
    P = np.linalg.solve(A, Z_aug.T).T
    n_floors = len(floor_multipliers)
    floors = np.zeros((len(Z_aug), n_floors), dtype=np.float64)
    norm = np.zeros((len(Z_aug), n_floors), dtype=np.float64)

    for start in range(0, len(Z_aug), block_size):
        sl = slice(start, min(start + block_size, len(Z_aug)))
        h_abs = np.abs(P[sl] @ X_aug.T) / (float(n) * p[None, :])
        mean_abs = h_abs @ p
        floors[sl] = mean_abs[:, None] * floor_multipliers[None, :]
        for l_idx in range(n_floors):
            norm[sl, l_idx] = np.maximum(h_abs, floors[sl, l_idx : l_idx + 1]) @ p

    return P, floors, norm


def ville_certify_ridge(
    X_ref: np.ndarray,
    y_sketch: Sequence,
    X_query: np.ndarray,
    sketch_res: SketchResult,
    classes: Optional[Sequence] = None,
    delta: float = 0.05,
    use_des_raj_candidate: bool = True,
    bets: Sequence[float] = (0.1, 0.25, 0.5, 0.8),
    floor_multipliers: Sequence[float] = (0.0, 2.0, 4.0),
    family_multiplier: int = 1,
) -> VilleCertificateResult:
    """Certify query-level agreement with the full-reference ridge classifier (Algorithm 1).

    Uses ONLY the unlabeled full reference embedding `X_ref` (n x d) and the m revealed
    labels `y_sketch` on `sketch_res.indices`, never querying the remaining n - m labels.
    Guarantees anytime familywise false-certification probability <= delta (Theorem 3.6).
    """
    if not (0.0 < delta < 1.0):
        raise ValueError("Familywise error level delta must lie in (0, 1).")
    if sketch_res.proposal_p is None or sketch_res.law_class != "P":
        raise ValueError(
            f"Ville certification requires a Class-P sampler with known positive proposal p (got '{sketch_res.method}')."
        )

    X_ref = np.asarray(X_ref, dtype=np.float64)
    X_query = np.asarray(X_query, dtype=np.float64)
    y_sk_raw = np.asarray(y_sketch)
    m = len(sketch_res.indices)
    if len(y_sk_raw) != m:
        raise ValueError(f"Length of y_sketch ({len(y_sk_raw)}) must match sketch size m={m}.")

    vocab = np.asarray(classes) if classes is not None else np.unique(y_sk_raw)
    K = len(vocab)
    if K < 2:
        raise ValueError("Ville certification requires at least K >= 2 classes in vocabulary.")
    class_to_int = {c: i for i, c in enumerate(vocab)}
    y_int = np.array([class_to_int[c] for c in y_sk_raw], dtype=np.int64)

    n = len(X_ref)
    J = len(X_query)
    p = np.asarray(sketch_res.proposal_p, dtype=np.float64)
    X_aug = np.column_stack([X_ref, np.ones(n, dtype=np.float64)])
    Z_aug = np.column_stack([X_query, np.ones(J, dtype=np.float64)])

    G_aug = (X_aug.T @ X_aug) / float(n)
    eigs = np.linalg.eigvalsh(G_aug)
    pos = eigs[eigs > 0]
    lam_aug = float(np.median(pos)) if len(pos) > 0 else 1e-6
    reg = lam_aug * np.eye(X_aug.shape[1], dtype=np.float64)
    A = G_aug + reg

    bets_arr = np.asarray(bets, dtype=np.float64)
    floors_mult = np.asarray(floor_multipliers, dtype=np.float64)
    P, floors, norm = _precompute_query_envelopes(X_aug, Z_aug, A, p, floors_mult)

    idx = sketch_res.indices
    is_iid = sketch_res.meta.get("law") == "iid"
    if is_iid:
        mass = np.zeros(m, dtype=np.float64)
        rem = np.ones(m, dtype=np.float64)
    else:
        mass = p[idx]
        if sketch_res.remaining_mass is not None:
            rem = np.asarray(sketch_res.remaining_mass, dtype=np.float64)
        else:
            rem = 1.0 - np.r_[0.0, np.cumsum(mass)[:-1]]

    # Fit candidate sketch ridge classifier using only the m revealed labels
    w_fit = sketch_res.unbiased_weights if use_des_raj_candidate else sketch_res.equal_weights
    Xs = X_aug[idx]
    Y_sk = np.eye(K, dtype=np.float64)[y_int]
    Xw = Xs.T * w_fit
    theta_hat = np.linalg.solve(Xw @ Xs + reg, Xw @ Y_sk)
    ranking = np.argsort(-(Z_aug @ theta_hat), axis=1, kind="stable")
    cand_int = ranking[:, 0]

    # Sampled unlabeled contrast projections h_{j, I_t} = z_j^T A^{-1} x_{I_t} / (n p_{I_t})
    h_sk = (P @ Xs.T) / (float(n) * p[idx][None, :])
    log_threshold = float(np.log(float(J) * float(K - 1) * float(family_multiplier) / float(delta)))
    log_grid_size = float(np.log(float(len(floors_mult) * len(bets_arr))))

    min_rival_log_wealth = np.full(J, np.inf, dtype=np.float64)
    certified_mask = np.ones(J, dtype=bool)

    for j in range(J):
        a = int(cand_int[j])
        hj = h_sk[j]
        abs_hj = np.abs(hj)
        for r_col in range(1, K):
            b = int(ranking[j, r_col])
            sign = np.where(y_int == a, 1.0, np.where(y_int == b, -1.0, 0.0))
            total_log_e = -np.inf

            for l_idx in range(len(floors_mult)):
                D_jl = float(norm[j, l_idx])
                if D_jl <= 0.0:
                    continue
                v = np.maximum(abs_hj, floors[j, l_idx]) + hj * sign
                prefix_mass_v = np.r_[0.0, np.cumsum(mass * v)[:-1]]
                u_inc = (prefix_mass_v + rem * v) / D_jl - 1.0
                log_prod = np.log1p(bets_arr[:, None] * u_inc[None, :]).sum(axis=1)
                for lp in log_prod:
                    total_log_e = float(np.logaddexp(total_log_e, lp))

            log_e_mix = total_log_e - log_grid_size
            if log_e_mix < min_rival_log_wealth[j]:
                min_rival_log_wealth[j] = log_e_mix
            if not np.isfinite(log_e_mix) or log_e_mix < log_threshold:
                certified_mask[j] = False
                break

    return VilleCertificateResult(
        predictions=vocab[cand_int],
        certified_mask=certified_mask,
        certified_fraction=float(certified_mask.mean()),
        min_rival_log_wealth=min_rival_log_wealth,
        log_threshold=log_threshold,
        classes=vocab,
    )
