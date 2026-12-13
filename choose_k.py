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
k* = the k with the shortest walking distance on the validation orders, averaged over the splits.

Example:
    python choose_k.py --splits 20 --jobs 4
"""
import argparse
import csv
import statistics
import time
from types import SimpleNamespace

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


def one_split(sp):
    ctx, a = G["ctx"], G["a"]
    skus, train, _test = ctx.split(a.orders, sp)
    k_best, res, (fit, ck) = M.select_k(ctx, skus, train, a.orders, ks=a.ks, seed=sp, n_waves=a.waves)
    sil = {k: silhouette(skus, fit, ck[k]) for k in a.ks}
    print(f"split {sp:2d}: best k = {k_best} | " + " ".join(f"k{k}={res[k]:.1f}" for k in a.ks), flush=True)
    return [{"split": sp, "k": k, "val_walking": res[k], "silhouette": sil[k], "best_in_split": int(k == k_best)} for k in a.ks]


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
    ap.add_argument("--out", default="choose_k_runs.csv")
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

    print(f"\nMean over {a.splits} splits (walking distance of the validation waves: lower = better; silhouette: higher = better)")
    print(f"{'k':>4} {'walking (m)':>12} {'sd':>6} {'times best':>11} {'silhouette':>11}")
    for k in a.ks:
        v = [r["val_walking"] for r in rows if r["k"] == k]
        sil = [r["silhouette"] for r in rows if r["k"] == k]
        nbest = sum(r["best_in_split"] for r in rows if r["k"] == k)
        print(f"{k:>4} {statistics.mean(v):>12.1f} {statistics.pstdev(v):>6.1f} {nbest:>11d} {statistics.mean(sil):>11.3f}")
    k_star = min(a.ks, key=lambda k: (statistics.mean(r["val_walking"] for r in rows if r["k"] == k), k))
    print(f"\nk* = {k_star}  (shortest mean walking distance on the validation orders); in manual_sim.py K_STAR = {k_star}")
    print(f"({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
