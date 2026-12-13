# -*- coding: utf-8 -*-
"""
choose_k.py - choose ONE number of clusters k* for the data-mining plan.

For every split, 100 TRAIN orders are held out as validation orders, a cluster plan is built on the other train
orders for every k of the grid, and the validation orders are picked in the simulation (FCFS batching, dynamic
assignment, FCFS sequence).  The walking distance on the validation orders is averaged over the splits, and k* is the
k with the shortest mean walking distance.  Test orders are never used.

Example:
    python choose_k.py --batch-items 0 --batch-orders 4 --level-extra 1,0,2 --splits 20 --ks 2 3 4 5 6 8 10 12 15 20
"""
import argparse
import csv
import statistics
from types import SimpleNamespace

import manual_sim as M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="archive/order_products__train.csv")
    ap.add_argument("--products", default="archive/products.csv")
    ap.add_argument("--splits", type=int, default=20)
    ap.add_argument("--orders", type=int, default=100)
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 3, 4, 5, 6, 8, 10, 12, 15, 20])
    M.add_picking_args(ap)
    ap.add_argument("--out", default="choose_k_runs.csv")
    a = ap.parse_args()
    a.synthetic, a.split_seed = False, 0
    data = M.load_data(a)
    ctx = M.Ctx(data, M.mcfg_from_args(a), SimpleNamespace(split_seed=0))
    print(f"batch capacity={ctx.mcfg.batch_items} items (0 = fixed {ctx.mcfg.batch_orders} orders per batch) | "
          f"splits={a.splits} | k grid={a.ks}", flush=True)

    rows, per_k = [], {k: [] for k in a.ks}
    for sp in range(a.splits):
        skus, train, _test = ctx.split(a.orders, sp)
        k_best, res = M.select_k(ctx, skus, train, a.orders, ks=a.ks)
        for k in a.ks:
            per_k[k].append(res[k])
            rows.append({"split": sp, "k": k, "val_walking": res[k], "best_in_split": int(k == k_best)})
        print(f"split {sp:2d}: best k = {k_best} | " + " ".join(f"k{k}={res[k]:.1f}" for k in a.ks), flush=True)

    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("\nMean walking distance on the validation orders (lower = better)")
    print(f"{'k':>4} {'mean':>10} {'sd':>8} {'times best':>11}")
    for k in a.ks:
        v = per_k[k]
        sd = statistics.pstdev(v) if len(v) > 1 else 0.0
        nbest = sum(r["best_in_split"] for r in rows if r["k"] == k)
        print(f"{k:>4} {statistics.mean(v):>10.1f} {sd:>8.1f} {nbest:>11d}")
    k_star = min(a.ks, key=lambda k: (statistics.mean(per_k[k]), k))
    print(f"\nk* = {k_star}  (shortest mean walking distance on the validation orders)")
    print(f"Next: in manual_sim.py set K_STAR = {k_star}")


if __name__ == "__main__":
    main()
