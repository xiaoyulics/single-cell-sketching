#!/usr/bin/env python3
"""Companion FP64 numerical verification script for V5 theoretical examples.

The companion script checks selected examples of ordered estimation (Theorem 4.1),
F1 algebra and query-histogram bounds (Theorem 4.5), multinomial occupancy and an
uncentered 1D linear-ridge interior maximizer (Theorem 4.5 / Appendix B.5), strong-coreset vs.
ARI partition changes (Theorem 4.3), the 2D ridge-leverage merge switch (Theorem 4.4),
one finite Ville null process (Theorem 4.6), and the side-residual successive DE
usability bound (Proposition C.2(i)).
"""
import itertools
import math
import numpy as np

rng = np.random.default_rng(20261216)

# ============================================================================
# 1. Theorem 3.1(i): Ordered Des Raj Unbiasedness & Hilbert MSE <= i.i.d. HH
# ============================================================================
print("[1] Checking Theorem 3.1(i): Ordered Des Raj unbiasedness & Hilbert MSE <= i.i.d. HH...")
n_small, m_small = 5, 3
p_small = np.array([0.38, 0.27, 0.18, 0.11, 0.06], dtype=np.float64)
assert abs(p_small.sum() - 1.0) < 1e-15
A_vecs = rng.standard_normal((n_small, 4))
mu_true = A_vecs.mean(axis=0)

prob_sum = 0.0
mean_raw = np.zeros(4)
mean_dr = np.zeros(4)
mse_dr = 0.0
inc_pi = np.zeros(n_small)

for seq in itertools.permutations(range(n_small), m_small):
    r0 = 1.0
    r1 = 1.0 - p_small[seq[0]]
    r2 = 1.0 - p_small[seq[0]] - p_small[seq[1]]
    pr = (p_small[seq[0]] / r0) * (p_small[seq[1]] / r1) * (p_small[seq[2]] / r2)
    prob_sum += pr
    for idx in seq:
        inc_pi[idx] += pr

    est_raw = A_vecs[list(seq)].mean(axis=0)
    rems = np.array([r0, r1, r2])
    ps = p_small[list(seq)]
    w_dr = (np.array([2.0, 1.0, 0.0]) + rems / ps) / (m_small * n_small)
    est_dr = (w_dr[:, None] * A_vecs[list(seq)]).sum(axis=0)

    mean_raw += pr * est_raw
    mean_dr += pr * est_dr
    mse_dr += pr * float(np.sum((est_dr - mu_true) ** 2))

mse_hh = float(
    np.sum(p_small[:, None] * ((A_vecs / (n_small * p_small[:, None]) - mu_true[None, :]) ** 2))
    / m_small
)
expected_raw_target = ((inc_pi / m_small)[:, None] * A_vecs).sum(axis=0)

assert abs(prob_sum - 1.0) < 1e-14, f"prob_sum={prob_sum}"
assert np.max(np.abs(mean_dr - mu_true)) < 1e-14, f"DR bias={mean_dr - mu_true}"
assert np.max(np.abs(mean_raw - expected_raw_target)) < 1e-14
assert mse_dr <= mse_hh + 1e-14, f"MSE DR {mse_dr} > MSE HH {mse_hh}"
# Confirm pi_i differs from both m * p_i and 1 - (1 - p_i)^m
assert not np.allclose(inc_pi, m_small * p_small)
assert not np.allclose(inc_pi, 1.0 - (1.0 - p_small) ** m_small)
# Check single-path (1,4,2) 1-indexed = (0,3,1) 0-indexed realized sum 0.8771221
w_path = (np.array([2.0, 1.0, 0.0]) + np.array([1.0, 0.62, 0.51]) / p_small[[0, 3, 1]]) / 15.0
assert abs(w_path.sum() - 0.8771221) < 1e-6
print(
    f"    PASS! prob_sum=1.0, max|E[DR]-mu|={np.max(np.abs(mean_dr-mu_true)):.2e}, "
    f"MSE_DR={mse_dr:.6f} <= MSE_HH={mse_hh:.6f}"
)

# ============================================================================
# 2. Theorem 3.5(i)-(ii): F1 Algebra, Ceiling & Query-Histogram Lower Bound
# ============================================================================
print("[2] Checking Theorem 3.5(i)-(ii): F1 algebra, precision ceiling & query-histogram floor...")
for _ in range(5000):
    K = 6
    N_k = rng.integers(10, 500, size=K)
    conf = np.zeros((K, K), dtype=np.int64)
    for k in range(K):
        conf[k] = rng.multinomial(N_k[k], rng.dirichlet(np.ones(K)))
    N_tot = N_k.sum()
    f_qry = N_k / N_tot
    f_pred = conf.sum(axis=0) / N_tot

    f1s = []
    tv_lb_terms = []
    for k in range(K):
        tp = conf[k, k]
        fn = N_k[k] - tp
        fp = conf[:, k].sum() - tp
        a_k = fn / N_k[k]
        b_k = fp / N_k[k]
        f1_k = (2.0 * tp) / (2.0 * tp + fn + fp) if (2 * tp + fn + fp) > 0 else 0.0
        loss_exact = (a_k + b_k) / (2.0 - a_k + b_k)
        loss_split = (a_k / (2.0 - a_k)) + (2.0 * (1.0 - a_k) * b_k) / (
            (2.0 - a_k) * (2.0 - a_k + b_k)
        )
        assert abs((1.0 - f1_k) - loss_exact) < 1e-14
        assert abs(loss_exact - loss_split) < 1e-14
        assert 0.5 * a_k <= (1.0 - f1_k) + 1e-14
        assert (1.0 - f1_k) <= a_k + 0.5 * b_k + 1e-14
        assert f1_k <= 2.0 / (2.0 + b_k) + 1e-14
        f1s.append(f1_k)
        tv_lb_terms.append(abs(f_pred[k] - f_qry[k]) / (f_qry[k] + f_pred[k]))
    macro_f1 = np.mean(f1s)
    assert (1.0 - macro_f1) >= np.mean(tv_lb_terms) - 1e-14
print("    PASS! 5,000 random confusion matrices satisfied every equality and inequality to 1e-14.")

# ============================================================================
# 3. Theorem 3.5(iii): i.i.d. Occupancy & Uncentered 1D Linear-Ridge Proposal
# ============================================================================
print("[3] Checking Theorem 3.5(iii): uncentered 1D linear-ridge q=(0.1,0.8,0.1) & interior maximizer...")
counts_3 = np.array([9_990_000, 9_900, 100], dtype=np.int64)
f_sites = counts_3 / counts_3.sum()
x_1d = np.array([math.sqrt(0.1 / 0.999), -math.sqrt(0.8 / 0.00099), 100.0], dtype=np.float64)
# For EVERY positive ridge lam > 0 in 1D uncentered design, site leverage share is proportional to f_r * x_r^2
for lam_test in [1e-4, 0.5, 10.0, 1e3]:
    G_1d = float(np.sum(f_sites * (x_1d ** 2)))
    site_lev = f_sites * (x_1d ** 2) / (G_1d + lam_test)
    q_realized = site_lev / site_lev.sum()
    assert np.allclose(q_realized, np.array([0.1, 0.8, 0.1]), atol=1e-14)

# Verify query distance ordering for 100 class-1 queries at z=51 and 1 class-2 query at x_2:
z_common = 51.0
z_rare = x_1d[1]
assert abs(z_common - x_1d[2]) < abs(z_common - x_1d[0]) < abs(z_common - x_1d[1])
assert abs(z_rare - x_1d[1]) < abs(z_rare - x_1d[0]) < abs(z_rare - x_1d[2])

# Check successive bounds at alpha = 0, 0.05, 1 for m = 50:
m_int = 50
q_sites = np.array([0.1, 0.8, 0.1])
p_a05 = 0.95 * f_sites + 0.05 * q_sites
p_max_a05 = max(p_a05[0] / counts_3[0], p_a05[1] / counts_3[1], p_a05[2] / counts_3[2])
miss_site2_a05 = (1.0 - p_a05[1]) ** m_int
hit_site3_a05 = m_int * p_a05[2] / (1.0 - (m_int - 1) * p_max_a05)
prob_good_a05 = 1.0 - (1.0 - p_a05[0]) ** m_int - miss_site2_a05 - hit_site3_a05
assert miss_site2_a05 < 0.1237 and hit_site3_a05 < 0.2511 and prob_good_a05 > 0.6251

# Also retain i.i.d. multinomial occupancy check on this 1D linear-ridge geometry:
def iid_macro_f1_1d_ridge(alpha):
    p = (1.0 - alpha) * f_sites + alpha * q_sites
    ef1 = 0.0
    for mask in range(1, 8):
        in_set = [i for i in range(3) if (mask >> i) & 1]
        out_set = [i for i in range(3) if not ((mask >> i) & 1)]
        prob = 0.0
        for r in range(1 << len(in_set)):
            extra_miss = [in_set[j] for j in range(len(in_set)) if (r >> j) & 1]
            tot_miss_mass = sum(p[i] for i in out_set + extra_miss)
            sign = -1.0 if (bin(r).count("1") % 2 == 1) else 1.0
            prob += sign * ((1.0 - tot_miss_mass) ** m_int)
        if prob <= 0:
            continue
        h1, h2, h3 = [(mask >> i) & 1 for i in range(3)]
        # Common queries (100) at 51 prefer sites (3, 1, 2) -> labels (1, 0, 1)
        pred_c = 1 if h3 else (0 if h1 else 1)
        # Rare query (1) at x_2 prefers sites (2, 1, 3) -> labels (1, 0, 1)
        pred_r = 1 if h2 else (0 if h1 else 1)
        tp_c = 100 if pred_c == 0 else 0
        fn_c = 100 - tp_c
        fp_c = 1 if pred_r == 0 else 0
        tp_r = 1 if pred_r == 1 else 0
        fn_r = 1 - tp_r
        fp_r = 100 if pred_c == 1 else 0
        f1_c = (2 * tp_c) / (2 * tp_c + fn_c + fp_c) if (2 * tp_c + fn_c + fp_c) > 0 else 0.0
        f1_r = (2 * tp_r) / (2 * tp_r + fn_r + fp_r) if (2 * tp_r + fn_r + fp_r) > 0 else 0.0
        ef1 += prob * 0.5 * (f1_c + f1_r)
    return ef1

f1_a0 = iid_macro_f1_1d_ridge(0.0)
f1_a005 = iid_macro_f1_1d_ridge(0.05)
f1_a1 = iid_macro_f1_1d_ridge(1.0)
assert f1_a0 < 0.53 and f1_a1 < 0.02 and f1_a005 > 0.68
print(
    f"    PASS! 1D ridge q=(0.1,0.8,0.1), successive P(H1&H2&~H3)>{prob_good_a05:.4f}, "
    f"i.i.d. E[F1]: a=0->{f1_a0:.4f}, a=0.05->{f1_a005:.4f}, a=1->{f1_a1:.4f}"
)

# ============================================================================
# 4. Theorem 3.3: Exact Gram + Strong eps-Coreset with 0.9000 ARI Loss
# ============================================================================
print("[4] Checking Theorem 3.3: Exact Gram + eps-coreset with unique optima & 0.9000 ARI loss...")
from sklearn.metrics import adjusted_rand_score

eps_test = 0.01
h_val = int(math.ceil(1.0 + 2.0 / eps_test)) + 500
cnt_pop = np.array([h_val - 1, h_val, h_val + 1])
cnt_sk = np.array([h_val + 1, h_val, h_val - 1])
ratios = cnt_sk / cnt_pop
assert np.all((ratios >= 1.0 - eps_test) & (ratios <= 1.0 + eps_test))
assert ((-1) ** 2 * cnt_pop[0] + 1 ** 2 * cnt_pop[2]) == ((-1) ** 2 * cnt_sk[0] + 1 ** 2 * cnt_sk[2]) == 2 * h_val
cost_pop_L = cnt_pop[0] * cnt_pop[1] / (cnt_pop[0] + cnt_pop[1])
cost_pop_R = cnt_pop[1] * cnt_pop[2] / (cnt_pop[1] + cnt_pop[2])
cost_sk_L = cnt_sk[0] * cnt_sk[1] / (cnt_sk[0] + cnt_sk[1])
cost_sk_R = cnt_sk[1] * cnt_sk[2] / (cnt_sk[1] + cnt_sk[2])
assert cost_pop_L < cost_pop_R and cost_sk_R < cost_sk_L
y_pop_opt = np.concatenate([np.zeros(cnt_pop[0] + cnt_pop[1], dtype=int), np.ones(cnt_pop[2], dtype=int)])
y_sk_opt = np.concatenate([np.zeros(cnt_pop[0], dtype=int), np.ones(cnt_pop[1] + cnt_pop[2], dtype=int)])
ari_gap_val = 1.0 - adjusted_rand_score(y_pop_opt, y_sk_opt)
assert abs(ari_gap_val - 0.9) < 1e-3
print(f"    PASS! Max weight ratio err={np.max(np.abs(ratios-1)):.4f} < {eps_test}, Gram exact, ARI loss={ari_gap_val:.6f}")

# ============================================================================
# 5. Theorem 3.4: 2D Ridge-Leverage Merge Switch & Limiting ARI 1/252501
# ============================================================================
print("[5] Checking Theorem 3.4: 2D merge switch at alpha* = 0.218686 & limiting ARI = 1/252501...")
sites = np.array([[-1.0, 0.0], [1.0, 0.0], [1.0, 4.0]])
u_mass = np.array([0.495, 0.495, 0.010])
mu_2d = (u_mass[:, None] * sites).sum(axis=0)
Zc = sites - mu_2d
V_2d = (u_mass[:, None, None] * (Zc[:, :, None] * Zc[:, None, :])).sum(axis=0)
s_2d = np.sqrt(np.sort(np.linalg.eigvalsh(V_2d))[::-1])
lam_2d = (0.5 * (s_2d[0] + s_2d[1])) ** 2
assert abs(lam_2d - 0.487575) < 1e-12, f"lam_2d={lam_2d}"
lev_per_unit = np.einsum("ij,jk,ik->i", Zc, np.linalg.inv(V_2d + lam_2d * np.eye(2)), Zc)
q_2d = (u_mass * lev_per_unit) / np.sum(u_mass * lev_per_unit)

def gap_AB_minus_BC(alpha):
    m_a = (1.0 - alpha) * u_mass + alpha * q_2d
    a, b, c = m_a[0], m_a[1], m_a[2]
    J_AB = 4.0 * a * b / (a + b)
    J_BC = 16.0 * b * c / (b + c)
    J_AC = 20.0 * a * c / (a + c)
    assert J_AC > J_BC
    return J_AB - J_BC

lo, hi = 0.0, 1.0
for _ in range(80):
    mid = 0.5 * (lo + hi)
    if gap_AB_minus_BC(mid) > 0:
        lo = mid
    else:
        hi = mid
alpha_star = 0.5 * (lo + hi)
assert abs(alpha_star - 0.2186855757432) < 1e-10

# Exact limiting pair-proportion ARI between P_BC = ({A}, {B,C}) and P_AB = ({A,B}, {C}):
joint_sq = 0.495 ** 2 + 0.495 ** 2 + 0.010 ** 2
marg_bc = 0.495 ** 2 + 0.505 ** 2
marg_ab = 0.990 ** 2 + 0.010 ** 2
exp_sq = marg_bc * marg_ab
lim_ari = (joint_sq - exp_sq) / (0.5 * (marg_bc + marg_ab) - exp_sq)
assert abs(lim_ari - (1.0 / 252501.0)) < 1e-15
print(f"    PASS! lam={lam_2d:.6f}, alpha*={alpha_star:.10f}, limiting ARI = 1/252501 = {lim_ari:.11f}")

# ============================================================================
# 6. Theorem 3.6: Exhaustive Finite-Path Check of One Ville Null Process
# ============================================================================
print("[6] Checking Theorem 3.6: finite-population Ville supermartingale crossing prob <= 1/thresh...")
p6 = np.array([0.30, 0.25, 0.18, 0.12, 0.09, 0.06])
h6 = np.array([1.8, 1.4, -0.9, 2.1, -1.5, 0.7])
y6 = np.array([1, 0, 0, 1, 1, 0])
d01 = np.where(y6 == 0, 1.0, -1.0)
mu_01 = float(np.dot(p6, h6 * d01))
assert mu_01 < 0
t6 = np.abs(h6)
D6 = float(np.dot(p6, t6))
beta_bet = 0.6
thresh = 4.0

cross_prob = 0.0
tot_p = 0.0
for seq in itertools.permutations(range(6), 4):
    pr = 1.0
    rem = 1.0
    old = 0.0
    M_val = 1.0
    crossed = False
    for idx in seq:
        pr *= p6[idx] / rem
        val = t6[idx] + h6[idx] * d01[idx]
        U = (old + rem * val) / D6 - 1.0
        M_val *= 1.0 + beta_bet * U
        if M_val >= thresh:
            crossed = True
        old += p6[idx] * val
        rem -= p6[idx]
    tot_p += pr
    if crossed:
        cross_prob += pr

assert abs(tot_p - 1.0) < 1e-14
assert cross_prob <= (1.0 / thresh) + 1e-14
print(f"    PASS! Null mu_01={mu_01:.4f} <= 0, anytime crossing prob = {cross_prob:.5f} <= {1.0/thresh:.5f}")

# ============================================================================
# 7. Proposition C.2(i): Side-Residual Successive DE Usability Probability Bound
# ============================================================================
print("[7] Checking Proposition C.2(i): side-residual successive DE usability bound & tail-stable DR...")
from katana_suite.samplers_v5 import clean_proposal, des_raj_sequential_weights
p_ext = clean_proposal(np.array([0.7, 0.3, 1e-18]))
w_ext = des_raj_sequential_weights(p_ext, p_all=p_ext, selected_idx=np.array([0, 1, 2]))
assert abs(w_ext[-1] - (1.0 / 3.0)) < 1e-12, f"Expected 1/3 at census tail, got {w_ext[-1]}"
def check_de_usability_bound(p_vec, focal_idx, m_draw):
    p_vec = np.asarray(p_vec, dtype=np.float64)
    p_vec = p_vec / p_vec.sum()
    n_tot = len(p_vec)
    focal_set = set(focal_idx)
    comp_set = set(range(n_tot)) - focal_set

    # Exact failure probability over all ordered m_draw-tuples without replacement
    fail_exact = 0.0
    tot_mass = 0.0
    for seq in itertools.permutations(range(n_tot), m_draw):
        pr = 1.0
        rem = 1.0
        for idx in seq:
            pr *= p_vec[idx] / rem
            rem -= p_vec[idx]
        tot_mass += pr
        n_foc = sum(1 for idx in seq if idx in focal_set)
        n_cmp = m_draw - n_foc
        if n_foc < 2 or n_cmp < 2:
            fail_exact += pr
    assert abs(tot_mass - 1.0) < 1e-13

    # Repaired side-residual bound:
    bound_sum = 0.0
    for side in (focal_set, comp_set):
        side_p = np.array([p_vec[i] for i in side], dtype=np.float64)
        q_s = float(side_p.sum() - side_p.max()) if len(side_p) >= 2 else 0.0
        bound_sum += ((1.0 - q_s) ** m_draw) + m_draw * q_s * ((1.0 - q_s) ** (m_draw - 1))
    bound_val = min(1.0, bound_sum)
    assert fail_exact <= bound_val + 1e-13, f"Fail exact {fail_exact} > bound {bound_val}"
    return fail_exact, bound_val

# Edge case 1 (Codex A1 counterexample 1): 2 cells per side, uniform, m=2 -> failure = 1.0, bound = 1.0!
f1_ex, b1_ex = check_de_usability_bound([0.25, 0.25, 0.25, 0.25], [0, 1], 2)
assert abs(f1_ex - 1.0) < 1e-14 and abs(b1_ex - 1.0) < 1e-14
# Edge case 2 (Codex A1 counterexample 2): p = (0.01, 0.01, 0.97, 0.01), focal={0,1}, m=3 and m=4
f2_m3, b2_m3 = check_de_usability_bound([0.01, 0.01, 0.97, 0.01], [0, 1], 3)
f2_m4, b2_m4 = check_de_usability_bound([0.01, 0.01, 0.97, 0.01], [0, 1], 4)
# Edge case 3: 7-cell skewed population across m=4, 5, 6
for m_t in (4, 5, 6):
    check_de_usability_bound([0.04, 0.05, 0.06, 0.50, 0.20, 0.10, 0.05], [0, 1, 2], m_t)
print(
    f"    PASS! Exact failure <= side-residual bound across all edge cases "
    f"(n=4,m=2: {f1_ex:.3f}<={b1_ex:.3f}; skewed m=3: {f2_m3:.4f}<={b2_m3:.4f})."
)
print("\nALL 7 NUMERICAL VERIFICATION BLOCKS PASSED WITH ZERO VIOLATIONS!")
