"""Replay V4's 72 m=250 sketch runs for the three released PCA checkpoints.

Run python3 -B audit_v4_replay.py from any working directory. Add --save to
write audit_v4_replay.csv next to this script. Add --full-reference to print
the six full-data ARIs per dataset and compare seed zero with the V4 appendix.
The 1-NN complement excludes
the sketch at scoring time only. It remains transductive because the released
PCA and the sampler use every row and each method creates its own complement.
Rare classes are defined before sampling by full empirical prevalence < 2%.
All *_per_rare_* rates are unweighted means of per-class ratios, each divided
by that rare class's *true* count in the complement. In particular false
positives per rare truth can exceed one. No raw expression or donors are used.
"""
import argparse
import hashlib
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import scipy
from scipy.stats import pearsonr, wilcoxon
import sklearn
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE / "v4_code_and_data"
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "code"))
import sketch_bench as sb

CHECKPOINTS = {"bone_marrow": "bm_bench_inputs.npz",
               "lung": "lung_inputs.npz", "thymus": "thymus_inputs.npz"}
KEY = ["dataset", "method", "m", "seed"]
M = 250


def exact_grid(frame, axes):
    observed = pd.MultiIndex.from_frame(frame[list(axes)])
    expected = pd.MultiIndex.from_product(axes.values(), names=axes.keys())
    if not observed.is_unique or not observed.sort_values().equals(expected.sort_values()):
        raise ValueError(f"Missing, duplicate, or extra keys for {list(axes)}")
    if frame.isna().any().any():
        raise ValueError("Missing values in a result table")


def check_tables():
    base = pd.read_csv(RESULTS / "all9_benchmark.csv")
    info = pd.read_csv(RESULTS / "table1_datasets.csv").set_index("dataset")
    axes = dict(dataset=info.index, method=list(sb.SAMPLERS),
                m=[250, 500, 1000, 2000, 4000], seed=range(6))
    exact_grid(base, axes)
    print(f"Main CSV, {len(base)} complete unique keys")
    print("Mean transductive macro-F1 for m <= 500")
    print(base.loc[base.m <= 500].groupby("method").macro_f1.mean())
    avg = base.groupby(["dataset", "method"]).macro_f1.mean().unstack()
    print("All budgets, atlas-level differences vs uniform. Nominal Wilcoxon "
          "assumes independent units and symmetric null differences.")
    for method in ["RidgeLeverage", "Coreset", "RandProj+FPS"]:
        d = avg[method] - avg.Uniform
        print(method, "wins", int((d > 0).sum()), "median", d.median(),
              "two-sided p", wilcoxon(d, method="exact", alternative="two-sided").pvalue)
    print("Bone marrow mean ARI by size")
    print(base.query("dataset == 'bone_marrow'").groupby(["m", "method"]).ari.mean().unstack())
    print("Sampling seconds by method")
    print(base.groupby("method").sample_sec.agg(["mean", "max"]))
    for name in ["real_discreteness_vs_margin", "discreteness_margin_n9"]:
        table = pd.read_csv(RESULTS / (name + ".csv"))
        print(name, "Pearson across atlas rows", pearsonr(table.silhouette, table.ari_margin))
    de = pd.read_csv(RESULTS / "de_marker_recovery.csv")
    exact_grid(de, dict(axes, m=[500, 1000, 2000], seed=range(5)))
    counts = de[["dataset", "n_rare", "n_common"]].drop_duplicates().set_index("dataset")
    if not counts.index.is_unique:
        raise ValueError("DE label universe changes within an atlas")
    audit = info[["n_types"]].join(counts)
    audit["de_types"] = audit.n_rare + audit.n_common
    print(f"DE CSV, {len(de)} complete unique keys. Type-count discrepancies")
    print(audit[audit.de_types != audit.n_types])
    print("DE descriptive means only. Row alignment cannot be verified from these CSVs.")
    print(de.groupby(["m", "method"])[["rare_recovery", "common_recovery"]].mean())
    return base.set_index(KEY), info


def replay(dataset, path, expected, info):
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=False) as z:
        X = z["X"].astype(np.float64, copy=False)
        classes, y, counts = np.unique(z["labels"], return_inverse=True, return_counts=True)
    n, k = len(y), len(classes)
    if (X.shape != (n, 50) or not np.isfinite(X).all() or
            n != info.at[dataset, "n_cells"] or k != info.at[dataset, "n_types"]):
        raise ValueError(f"Unexpected PCA checkpoint for {dataset}")
    rare = counts / n < 0.02
    lev, _ = sb.ridge_leverage_scores(X)
    enrich = np.bincount(y, weights=lev / lev.sum(), minlength=k) / (counts / n)
    print(dataset, "RLS proposal Q_k/f_k among rare classes", enrich[rare].round(4))
    for method, sampler in sb.SAMPLERS.items():
        for seed in range(6):
            idx = sampler(X, M, seed=seed)
            if (idx.shape != (M,) or np.unique(idx).size != M or
                    idx.min() < 0 or idx.max() >= n):
                raise ValueError(f"Invalid sketch {dataset} {method} {seed}")
            ref = expected.loc[(dataset, method, M, seed)]
            held = np.ones(n, dtype=bool)
            held[idx] = False
            sketch_count = np.bincount(y[idx], minlength=k)
            coverage = np.mean(sketch_count[rare] > 0)
            tv = 0.5 * np.abs(sketch_count / M - counts / n).sum()
            km = KMeans(n_clusters=k, n_init=5, random_state=seed).fit(X[idx])
            # Both legacy consumers use the same sketch-to-cell 1-NN map.
            nn = KNeighborsClassifier(1).fit(X[idx], y[idx])
            near = nn.kneighbors(X, return_distance=False)[:, 0]
            pred = y[idx][near]
            lift = km.labels_[near]
            center = km.predict(X)
            ari = adjusted_rand_score(y, lift)
            f1 = f1_score(y, pred, average="macro")
            c = confusion_matrix(y[held], pred[held], labels=np.arange(k))
            truth = c.sum(axis=1)
            if (truth == 0).any():
                raise ValueError("A complement class vanished. Review macro denominator.")
            fp = c.sum(axis=0) - np.diag(c)
            fn = truth - np.diag(c)
            spill = c[np.ix_(~rare, rare)].sum(axis=0)
            yield dict(
                dataset=dataset, method=method, m=M, seed=seed, n=n, n_types=k,
                n_rare_types=int(rare.sum()), n_complement=n-M,
                checkpoint_sha256=file_hash,
                indices_sha256=hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest(),
                rare_type_coverage=coverage, tv=tv,
                rls_rare_types_below_uniform=int((enrich[rare] < 1).sum()),
                rls_min_rare_mass_ratio=enrich[rare].min(),
                macro_f1_all=f1,
                macro_f1_complement=f1_score(y[held], pred[held], average="macro"),
                fp_per_rare_truth=(fp[rare] / truth[rare]).mean(),
                common_fp_per_rare_truth=(spill / truth[rare]).mean(),
                fn_per_rare_truth=(fn[rare] / truth[rare]).mean(),
                ari_1nn_all=ari, ari_center_all=adjusted_rand_score(y, center),
                ari_1nn_complement=adjusted_rand_score(y[held], lift[held]),
                ari_center_complement=adjusted_rand_score(y[held], center[held]),
                center_lift_disagreement=(center != lift).mean(),
                full_center_sse=np.sum((X - km.cluster_centers_[center]) ** 2),
                v4_ari=ref.ari, v4_macro_f1=ref.macro_f1,
                absdiff_ari=abs(ari - ref.ari), absdiff_f1=abs(f1 - ref.macro_f1),
                absdiff_coverage=abs(coverage - ref.rare_recall),
                absdiff_tv=abs(tv - ref.tv_error))


def check_full_reference():
    reported = {"bone_marrow": 0.443, "lung": 0.493, "thymus": 0.392}
    for d, fn in CHECKPOINTS.items():
        with np.load(ROOT / "data" / fn, allow_pickle=False) as z:
            X, truth = z["X"], z["labels"]
        if len(np.unique(X, axis=0)) != len(X):
            raise ValueError("Full-data 1-NN self propagation requires a tie policy.")
        # Every full reference point is its own unique nearest neighbor.
        k = len(np.unique(truth))
        scores = [adjusted_rand_score(
            truth, KMeans(n_clusters=k, n_init=5, random_state=s).fit_predict(X))
            for s in range(6)]
        print(d, "reported full ARI", reported[d], "seeds 0..5", np.round(scores, 6),
              "mean", np.mean(scores))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="write the 72 per-run diagnostics")
    parser.add_argument("--full-reference", action="store_true",
                        help="also recompute full K-means ARI for six seeds per atlas")
    args = parser.parse_args()
    print("Versions", np.__version__, pd.__version__, scipy.__version__, sklearn.__version__,
          "(NumPy, pandas, SciPy, scikit-learn)")
    expected, info = check_tables()
    with threadpool_limits(limits=1):
        out = pd.DataFrame(row for d, fn in CHECKPOINTS.items()
                           for row in replay(d, ROOT / "data" / fn, expected, info))
        if args.full_reference:
            check_full_reference()
    exact_grid(out, dict(dataset=list(CHECKPOINTS), method=list(sb.SAMPLERS),
                         m=[M], seed=range(6)))
    errors = out.filter(regex="^absdiff_").max()
    print("Maximum absolute differences vs released V4 CSV")
    print(errors)
    cols = ["rare_type_coverage", "macro_f1_all", "macro_f1_complement",
            "fp_per_rare_truth", "common_fp_per_rare_truth", "fn_per_rare_truth",
            "ari_1nn_all", "ari_center_all"]
    print(out.groupby(["dataset", "method"])[cols].mean().round(6).to_string())
    if errors.max() > 1e-10:
        raise RuntimeError("V4 replay disagrees. Check data hashes and numerical environment.")
    if args.save:
        out.to_csv(HERE / "audit_v4_replay.csv", index=False)


if __name__ == "__main__":
    main()

