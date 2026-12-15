# -*- coding: utf-8 -*-
"""
choose_k.py - choose ONE number of clusters k* for the data-mining (hierarchical clustering) storage plan.

Data of every split (TRAIN orders only, the TEST orders are never used):
    TRAIN (48,000 orders) = FIT orders (42,000) + VALIDATION orders (6,000, i.e. 10% of all orders)
For every k of the grid:
    1. the SKUs are clustered on the FIT orders (average linkage on the Jaccard similarity) and the plan is built;
    2. performance indicator 1 (main): the plan picks 10 waves of 100 VALIDATION orders in the simulation
       (batch picking, 4 orders per batch, FCFS batching, dynamic assignment, FCFS sequence) -> mean walking distance;
    3. performance indicator 2 (cluster quality): the silhouette coefficient of the clusters with the distance 1 - J_ij,
       computed on the FIT orders (values near 1 = SKUs are much closer to their own cluster than to the next one).
    4. cluster structure (fit orders): size of the largest cluster, number of clusters with at least 6 SKUs (one section),
       size of the smallest cluster, and the share of all co-purchases (pairs of SKUs in the same order) that fall inside
       a cluster.
Result (20 splits): the walking distance hardly depends on k (757-761 m, < 0.5%; no k from 2 to 15 differs significantly
from k = 5). Larger k (20-30) walk slightly less only because the one large cluster is split up and the plan becomes
more like the frequency plan. The share of co-purchases inside the clusters falls quickly up to k = 4-6 and slowly after
that (elbow), and beyond k = 5 the new clusters hold only a few SKUs (less than one section). Therefore k* = 5
(manual_sim.K_STAR); the script prints all indicators so that the choice can be checked.

Example:
    python choose_k.py --splits 20 --jobs 4
"""
import argparse
import csv
import statistics
import time
from types import SimpleNamespace

import itertools
from collections import Counter

import numpy as np

import manual_sim as M
import rl2
import wh_sim as W

G = {}


def silhouette(skus, fit, clusters):
    """mean silhouette coefficient of a clustering, distance = 1 - Jaccard similarity (fit orders)."""
    f, C = rl2.dense_stats(skus, fit)                      # shares: f_i, c_ij
    J = np.where(C > 0, C / np.maximum(f[:, None] + f[None, :] - C, 1e-12), 0.0)
    Dm = 1.0 - J
    np.fill_diagonal(Dm, 0.0)
    pos = {s: i for i, s in enumerate(skus)}
    lab = np.zeros(len(skus), dtype=int)
    for c, members in enumerate(clusters):
        for s in members:
            lab[pos[s]] = c
    k = len(clusters)
    size = np.bincount(lab, minlength=k).astype(float)
    sums = np.zeros((len(skus), k))
    for c in range(k):
        sums[:, c] = Dm[:, lab == c].sum(axis=1)
    own = size[lab]
    a = np.where(own > 1, sums[np.arange(len(skus)), lab] / np.maximum(own - 1, 1), 0.0)
    mean_other = sums / np.maximum(size[None, :], 1)
    mean_other[np.arange(len(skus)), lab] = np.inf
    b = mean_other.min(axis=1)
    s = np.where(own > 1, (b - a) / np.maximum(np.maximum(a, b), 1e-12), 0.0)
    return float(s.mean())


def structure(fit, clusters):
    """(largest cluster, clusters with >= 6 SKUs, smallest cluster, % of co-purchases inside a cluster)"""
    lab = {s: c for c, members in enumerate(clusters) for s in members}
    co = Counter()
    for o in fit:
        for x, y in itertools.combinations(sorted(set(o)), 2):
            co[(x, y)] += 1
    inside = sum(v for (x, y), v in co.items() if x in lab and lab[x] == lab.get(y))
    sizes = sorted((len(c) for c in clusters), reverse=True)
    return sizes[0], sum(1 for z in sizes if z >= 6), sizes[-1], 100.0 * inside / max(sum(co.values()), 1)


def one_split(sp):
    ctx, a = G["ctx"], G["a"]
    skus, train, _test = ctx.split(a.orders, sp)
    k_best, res, (fit, ck) = M.select_k(ctx, skus, train, a.orders, ks=a.ks, seed=sp, n_waves=a.waves)
    sil = {k: silhouette(skus, fit, ck[k]) for k in a.ks}
    stc = {k: structure(fit, ck[k]) for k in a.ks}
    print(f"split {sp:2d}: best k = {k_best} | " + " ".join(f"k{k}={res[k]:.1f}" for k in a.ks), flush=True)
    return [{"split": sp, "k": k, "val_walking": res[k], "silhouette": sil[k], "best_in_split": int(k == k_best),
             "largest": stc[k][0], "clusters_6plus": stc[k][1], "smallest": stc[k][2], "copurchase_inside_pct": stc[k][3]} for k in a.ks]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="archive/order_products__train.csv")
    ap.add_argument("--products", default="archive/products.csv")
    ap.add_argument("--splits", type=int, default=20)
    ap.add_argument("--orders", type=int, default=100, help="orders per validation wave")
    ap.add_argument("--waves", type=int, default=10, help="validation waves per split")
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30])
    ap.add_argument("--jobs", type=int, default=1, help="splits run in parallel")
    M.add_picking_args(ap)
    ap.add_argument("--out", default="results/csv/choose_k_runs.csv")
    a = ap.parse_args()
    a.synthetic, a.split_seed = False, 0
    ctx = M.Ctx(M.load_data(a), M.mcfg_from_args(a), SimpleNamespace(split_seed=0))
    G.update(ctx=ctx, a=a)
    print(f"batch = {ctx.mcfg.batch_orders} orders | splits={a.splits} | validation: {a.waves} waves of {a.orders} orders | "
          f"k grid={a.ks}", flush=True)
    t0 = time.time()
    rows = [r for part in M.run_splits(one_split, range(a.splits), a.jobs) for r in part]
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    ks = a.ks
    val = {k: [r["val_walking"] for r in sorted(rows, key=lambda r: r["split"]) if r["k"] == k] for k in ks}
    ref = M.K_STAR if M.K_STAR in ks else ks[0]
    mean = lambda k, key: statistics.mean(r[key] for r in rows if r["k"] == k)
    print(f"\nMean over {a.splits} splits. Walking = validation walking distance (lower = better); p = paired t-test against k = {ref};")
    print("silhouette: higher = better; largest / smallest = cluster size in SKUs; >=6 = clusters with at least 6 SKUs (one section);")
    print("inside = share of all co-purchases (SKU pairs bought in the same order) that fall inside one cluster")
    print(f"{'k':>4} {'walking (m)':>12} {'sd':>6} {'p':>7} {'times best':>11} {'silhouette':>11} {'largest':>8} {'>=6':>6} {'smallest':>9} {'inside (%)':>11}")
    for k in ks:
        nbest = sum(r["best_in_split"] for r in rows if r["k"] == k)
        p = "-" if k == ref else M.fmt_p(M.paired_p(val[ref], val[k]))
        print(f"{k:>4} {statistics.mean(val[k]):>12.1f} {statistics.pstdev(val[k]):>6.1f} {p:>7} {nbest:>11d} {mean(k, 'silhouette'):>11.3f} "
              f"{mean(k, 'largest'):>8.1f} {mean(k, 'clusters_6plus'):>6.2f} {mean(k, 'smallest'):>9.1f} {mean(k, 'copurchase_inside_pct'):>11.1f}")
    k_walk = min(ks, key=lambda k: (statistics.mean(val[k]), k))
    print(f"\nShortest mean validation walking distance: k = {k_walk} ({statistics.mean(val[k_walk]):.1f} m); "
          f"k = {ref}: {statistics.mean(val[ref]):.1f} m ({100 * (statistics.mean(val[ref]) - statistics.mean(val[k_walk])) / statistics.mean(val[k_walk]):.1f}% more).")
    print(f"Used in all experiments: k* = manual_sim.K_STAR = {M.K_STAR} (elbow of the 'inside' curve; walking equal to all k from 2 to 15).")
    print(f"({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
