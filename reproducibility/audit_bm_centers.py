"""Exploratory bone-marrow test of the centroid-allocation hypothesis.

Run python3 -B audit_bm_centers.py. Inputs are the bundled PCA checkpoint and
the all9 table. No preprocessing, donor splits, or label transfer are involved.
Seeds are paired algorithmic replicates on one population, not biological n.
NumPy 2.3.5 and scikit-learn 1.7.2 were used for this run.

Full population: vary the fitting measure continuously, keeping all points.
This intervention p_alpha is NOT the finite-m successive inclusion measure.
Sketch: replicate V4 as 'native5'. Then compare unweighted and order-corrected
objectives on each identical RLS draw with a shared multistart bank ('paired6').
At full support and on each RLS support the same six starts are reused across
weights, three seeded from each endpoint. Select minimum fitting inertia.
This controls the bank, not which start wins or convergence to global optimum.

A unit is a cell. ari_1nn uses the nearest selected cell as in V4. At full
support this is the fitted partition. ari_center, SSE and all center attributes
use direct nearest-center assignments of ALL original cells, unweighted.
A small center attracts <1% of cells. A high-leverage center has a strict
majority in the global top decile of ridge scores. A rare center has a strict
majority of cells in types with <2% full prevalence. Mixed pairs are computed
from the V4 partition. A bulk pair is a cross-type pair where both types are
among the three most common (granulocyte, granulocytopoietic cell,
proerythroblast). co_bulk is the fraction of those pairs assigned together.
The granulocyte pair columns use just the two indicated types. The definitions
are exploratory, chosen after inspecting the data. No causal interpretation
at the biological level or confidence interval across donors is intended.
"""
import csv
import os
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
import numpy as np
from sklearn.cluster import KMeans, kmeans_plusplus
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "v4_code_and_data"
OUT = ROOT / "audit_bm_centers.csv"
SEEDS = range(6)
SIZES = (250, 500, 1000, 2000, 4000)
ALPHAS = (0., .25, .5, .75, 1.)


def successive_weights(masses):
    """Positive total weights, using the ORIGINAL order, t=1,...,m.

    At t the past total plus the remaining proposal mass times f(I_t)/p(I_t)
    is conditionally unbiased for sum_i f(i) under successive sampling.
    Average over t to obtain the coefficients below. This is a fixed-query
    property, not unbiasedness of fitted centers, ARI, or a ratio estimator.
    """
    m = len(masses)
    remaining = 1 - np.r_[0., np.cumsum(masses)[:-1]]
    assert np.all(remaining > 0) and np.all(masses > 0)
    return (np.arange(m - 1, -1, -1) + remaining / masses) / m


def make_bank(X, second, k, seed):
    rng = np.random.RandomState(200000 + seed)
    return [kmeans_plusplus(X, k, sample_weight=w, random_state=rng)[0]
            for w in (None, second) for _ in range(3)]


def fit(X, w, k, seed, bank):
    if bank is None:
        return KMeans(n_clusters=k, n_init=5, random_state=seed).fit(X), -1
    candidates = [KMeans(n_clusters=k, init=c, n_init=1, random_state=seed)
                  .fit(X, sample_weight=w) for c in bank]
    best = int(np.argmin([km.inertia_ for km in candidates]))
    return candidates[best], best


def main():
    with np.load(BASE / "data" / "bm_bench_inputs.npz", allow_pickle=False) as z:
        X = z["X"]
        labels, y, sizes = np.unique(z["labels"], return_inverse=True,
                                     return_counts=True)
    with (BASE / "results" / "all9_benchmark.csv").open() as f:
        ref = {(r["method"], int(r["m"]), int(r["seed"])): float(r["ari"])
               for r in csv.DictReader(f) if r["dataset"] == "bone_marrow"}
    n, k = len(X), len(sizes)
    g, h, e = np.argsort(-sizes)[:3]
    assert labels[[g, h, e]].tolist() == [
        "granulocyte", "granulocytopoietic cell", "proerythroblast"]
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    q = (U ** 2) @ (s**2 / (s**2 + np.median(s)**2))
    q /= q.sum()
    assert q.min() > 0
    top = q >= np.quantile(q, .9)
    rare = sizes[y] < .02 * n
    rows = []

    def record(seed, design, idx, near, measure, w, bank, alpha=""):
        full = idx is None
        m = n if full else len(idx)
        km, start = fit(X if full else X[idx], w, k, seed, bank)
        direct = km.predict(X)
        pred = direct if full else km.labels_[near]
        d2 = np.square(X - km.cluster_centers_[direct]).sum(axis=1)
        count = np.bincount(direct, minlength=k)
        majority = lambda mask: int(np.sum(
            2 * np.bincount(direct[mask], minlength=k) > count))
        a = np.bincount(k * y + pred, minlength=k*k).reshape(k, k)
        ari = adjusted_rand_score(y, pred)
        pairs = ((g, h), (g, e), (h, e))
        denom = sum(sizes[i]*sizes[j] for i, j in pairs)
        delta = ari - ref[(design, m, seed)] if bank is None else ""
        rows.append(dict(seed=seed, design=design, m=m, measure=measure,
                         alpha=alpha, starts="native5" if bank is None else "paired6",
                         best_start=start, ari_1nn=ari, v4_delta=delta,
                         ari_center=adjusted_rand_score(y, direct),
                         n_small=int(np.sum((count > 0) & (count < .01*n))),
                         n_high=majority(top), n_rare=majority(rare),
                         largest_share=count.max()/n,
                         co_bulk=sum(a[i] @ a[j] for i, j in pairs)/denom,
                         co_gran_granpo=a[g] @ a[h]/(sizes[g]*sizes[h]),
                         co_gran_proery=a[g] @ a[e]/(sizes[g]*sizes[e]),
                         mixed_all=(np.square(a.sum(0)).sum() - np.square(a).sum())
                                   / (n*(n-1)),
                         cost_u=d2.mean(), cost_q=q @ d2,
                         fit_inertia_per_mass=km.inertia_/(m if w is None else w.sum())))

    for seed in SEEDS:
        bank = make_bank(X, n*q, k, seed)
        for alpha in ALPHAS:
            record(seed, "full", None, None, "mixture", (1-alpha)+alpha*n*q,
                   bank, alpha)
        for m in SIZES:
            for design, p in (("Uniform", None), ("RidgeLeverage", q)):
                idx = np.random.default_rng(seed).choice(n, size=m, replace=False, p=p)
                # Retain draw order. No sorting or deduplication after choice.
                near = (KNeighborsClassifier(n_neighbors=1)
                        .fit(X[idx], np.arange(m)).predict(X))
                record(seed, design, idx, near, "raw", None, None)
                if p is not None:
                    w = successive_weights(p[idx])
                    bank = make_bank(X[idx], w, k, seed)
                    record(seed, design, idx, near, "raw", None, bank)
                    record(seed, design, idx, near, "sequential", w, bank)
        print(f"Finished seed {seed}", flush=True)
    assert len(rows) == len(SEEDS)*(len(ALPHAS)+4*len(SIZES))
    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Max |V4 replication delta|",
          max(abs(r["v4_delta"]) for r in rows if r["starts"] == "native5"))
    print(f"Wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    with threadpool_limits(1):
        main()

