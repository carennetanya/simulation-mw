# -*- coding: utf-8 -*-
"""kmeans_plan.py - k-means as a comparison for the hierarchical (average linkage) clustering.

SKU features = row of the Jaccard co-purchase similarity matrix (TRAIN orders only), so every SKU i is described by the
vector J_i = (J_i1, ..., J_i546): how similar it is to all other SKUs. The features are NOT positions in the warehouse;
the walking distance in the warehouse is used only afterwards, when the clusters are placed (wh_sim.pack_clusters).

Distance: Manhattan (rectilinear, L1) distance  |J_i - mu|_1 = sum_j |J_ij - mu_j|  (default), as agreed with the professor.
Centre of a cluster: with the Manhattan distance, the point that minimizes the total distance to the members of a cluster
is the coordinate-wise MEDIAN of their feature vectors (with the Euclidean distance it would be the mean). The algorithm
therefore alternates (1) assign every SKU to the nearest centre (Manhattan) and (2) set every centre to the median of
its members, until no SKU changes its cluster; 10 random starts (k-means++ seeding), the start with the smallest
total Manhattan distance is kept. metric="euclidean" gives the old version (sklearn KMeans).

Run:  python kmeans_plan.py --splits 5 --ks 5 10 20
Output: kmeans_compare.csv and a table with walking distance / makespan (mean over splits, improvement vs random).
"""
import argparse, csv, statistics, time
from types import SimpleNamespace
import numpy as np
import wh_sim as W, manual_sim as M
from instacart_patch import load_instacart


def jaccard_rows(skus, train):
    idx = {s: i for i, s in enumerate(skus)}
    B = np.zeros((len(skus), len(train)), dtype=np.float32)
    for j, o in enumerate(train):
        for s in set(o):
            B[idx[s], j] = 1
    inter = B @ B.T
    cnt = B.sum(1)
    union = cnt[:, None] + cnt[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        S = np.where(union > 0, inter / union, 0.0)
    np.fill_diagonal(S, 1.0)
    return S


def _l1(X, C):
    """Manhattan distance of every row of X to every centre of C -> (n, k)"""
    return np.abs(X[:, None, :] - C[None, :, :]).sum(axis=2)


def kmeans_manhattan(X, k, n_init=10, max_iter=100, seed=0):
    """k-means with the Manhattan (L1) distance; the centre of a cluster is the coordinate-wise median of its members.
    -> labels (one cluster index per row of X)"""
    rng = np.random.default_rng(seed)
    n = len(X)
    best_cost, best_lab = np.inf, None
    for _ in range(n_init):
        # k-means++ seeding with the Manhattan distance
        cen = [X[rng.integers(n)]]
        dmin = np.abs(X - cen[0]).sum(axis=1)
        for _ in range(1, k):
            tot = dmin.sum()
            c = X[rng.choice(n, p=dmin / tot)] if tot > 0 else X[rng.integers(n)]
            cen.append(c)
            dmin = np.minimum(dmin, np.abs(X - c).sum(axis=1))
        cen = np.array(cen)
        lab = None
        for _ in range(max_iter):
            D = _l1(X, cen)
            new = D.argmin(axis=1)
            for c in range(k):                         # an empty cluster takes the SKU that is farthest from its centre
                if not np.any(new == c):
                    far = int(D[np.arange(n), new].argmax())
                    new[far] = c
                    D[far, :] = 0
            if lab is not None and np.array_equal(new, lab):
                break
            lab = new
            cen = np.array([np.median(X[lab == c], axis=0) for c in range(k)])
        cost = float(_l1(X, cen)[np.arange(n), lab].sum())
        if cost < best_cost:
            best_cost, best_lab = cost, lab.copy()
    return best_lab


def kmeans_clusters(skus, train, k, seed=0, metric="manhattan"):
    X = jaccard_rows(skus, train)
    if metric == "manhattan":
        lab = kmeans_manhattan(X, k, n_init=10, seed=seed)
    else:
                lab = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
    out = {}
    for s, l in zip(skus, lab):
        out.setdefault(int(l), []).append(s)
    return list(out.values())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="archive")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20])
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    orders = load_instacart(f"{a.folder}/products.csv", f"{a.folder}/order_products__train.csv", 546, 60000)
    ctx = M.Ctx(orders, M.MCfg(), SimpleNamespace(split_seed=0))
    res = {}
    for sp in range(a.splits):
        t0 = time.time()
        skus, train, test = ctx.split(100, sp)
        f = W.sku_frequency(train)
        plans = {"random": None, "frequency": W.assign_frequency(skus, ctx.slots, train)}
        ck, _ = W.cluster_skus_k(skus, train, a.ks)
        for k in a.ks:
            plans[f"hier k={k}"] = W.pack_clusters(ck[k], f, ctx.slots)
            km = kmeans_clusters(skus, train, k, sp)
            plans[f"kmeans k={k}"] = W.pack_clusters(km, f, ctx.slots)
            if sp == 0:
                print(f"k={k} sizes  hier: {sorted(map(len, ck[k]), reverse=True)[:8]}  kmeans: {sorted(map(len, km), reverse=True)[:8]}")
        for name, asg in plans.items():
            if name == "random":
                rr = [M.simulate(ctx.walk, ctx.mcfg, W.assign_random(skus, ctx.slots, 1000 + sd), test) for sd in range(a.seeds)]
                r = {m: statistics.mean(x[m] for x in rr) for m in ("walk_m", "makespan")}
            else:
                k_ = M.simulate(ctx.walk, ctx.mcfg, asg, test)
                r = {m: k_[m] for m in ("walk_m", "makespan")}
            res.setdefault(name, []).append(r)
        print(f"split {sp} done ({time.time() - t0:.0f}s)", flush=True)
    base = res["random"]
    rows = []
    for name, rs in res.items():
        w = statistics.mean(r["walk_m"] for r in rs); mk = statistics.mean(r["makespan"] for r in rs)
        iw = statistics.mean(100 * (b["walk_m"] - r["walk_m"]) / b["walk_m"] for b, r in zip(base, rs))
        im = statistics.mean(100 * (b["makespan"] - r["makespan"]) / b["makespan"] for b, r in zip(base, rs))
        rows.append((name, w, mk, iw, im))
    print(f"\n{'plan':16s} {'walk (m)':>9s} {'makespan':>9s} {'walk impr.':>11s} {'mksp impr.':>11s}")
    for r in rows:
        print(f"{r[0]:16s} {r[1]:9.1f} {r[2]:9.0f} {r[3]:10.1f}% {r[4]:10.1f}%")
    print("\nPaired t-test on walking distance over splits (p):")
    wk = {n: [r["walk_m"] for r in rs] for n, rs in res.items()}
    for k in a.ks:
        print(f"  k={k}: kmeans vs hier p={M.fmt_p(M.paired_p(wk[f'hier k={k}'], wk[f'kmeans k={k}']))} | "
              f"kmeans vs frequency p={M.fmt_p(M.paired_p(wk['frequency'], wk[f'kmeans k={k}']))} | "
              f"hier vs frequency p={M.fmt_p(M.paired_p(wk['frequency'], wk[f'hier k={k}']))}")
    with open("kmeans_compare.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["plan", "walk_m", "makespan", "walk_impr_pct", "makespan_impr_pct"]); w.writerows(rows)