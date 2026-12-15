# -*- coding: utf-8 -*-
"""
lam_validation.py - choose LAM (weight of the co-purchase term in the RL v2 cost) on VALIDATION orders.

Same protocol as choose_k.py (the TEST orders are never used):
    TRAIN (48,000 orders) = FIT orders (42,000) + VALIDATION orders (6,000)
For every split and every LAM: RL v2 is trained on the FIT orders, the plan picks 10 waves of 100 VALIDATION orders
(batch picking, 4 orders per batch, FCFS batching, dynamic assignment, FCFS sequence), and the mean walking distance is
recorded. The walking distance hardly changes once LAM is large enough, so the SMALLEST LAM whose mean walking distance is
within --tol % (default 0.5%) of the best one is used in all experiments.

Example:
    python lam_validation.py --splits 20 --jobs 4
"""
import argparse
import csv
import statistics
import time
from types import SimpleNamespace

import numpy as np

import manual_sim as M
import rl2
import rl_storage as R1
import wh_sim as W

G = {}


def one_split(sp):
    ctx, a = G["ctx"], G["a"]
    secs, slots_of, D, dst, sidx = G["tables"]
    skus, train, _test = ctx.split(a.orders, sp)
    fit, val = M.train_val_split(train, sp)
    waves = M.val_waves(val, a.orders, a.waves)
    fasg = W.assign_frequency(skus, ctx.slots, fit)
    out = [{"split": sp, "lam": 0.0, "plan": "frequency", "val_walking": M.val_walking(ctx, fasg, waves)}]
    f, C = rl2.dense_stats(skus, fit)
    s0 = np.array([sidx[fasg[x].sec] for x in skus])
    for lam in a.lam_list:
        s, _, _ = rl2.train_improve(f, C, D, dst, s0, lam=lam, seed=sp)
        asg = rl2.to_assignment(s, skus, f, secs, slots_of)
        out.append({"split": sp, "lam": lam, "plan": "rl_v2", "val_walking": M.val_walking(ctx, asg, waves)})
    print(f"split {sp} done", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="archive/order_products__train.csv")
    ap.add_argument("--products", default="archive/products.csv")
    ap.add_argument("--splits", type=int, default=20)
    ap.add_argument("--orders", type=int, default=100, help="orders per validation wave")
    ap.add_argument("--waves", type=int, default=10, help="validation waves per split")
    ap.add_argument("--lams", default="0,0.4,0.8,1.6,3.2,6.4,12.8,25.6")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--tol", type=float, default=0.5, help="tolerance (%%) for choosing the smallest LAM that is as good as the best")
    M.add_picking_args(ap)
    ap.add_argument("--out", default="results/csv/lam_validation_runs.csv")
    a = ap.parse_args()
    a.synthetic, a.split_seed = False, 0
    a.lam_list = [float(x) for x in a.lams.split(",")]
    ctx = M.Ctx(M.load_data(a), M.mcfg_from_args(a), SimpleNamespace(split_seed=0))
    secs, slots_of, D, dst, _ = R1.section_tables(ctx)
    G.update(ctx=ctx, a=a, tables=(secs, slots_of, D, dst, {s: k for k, s in enumerate(secs)}))
    t0 = time.time()
    rows = [r for part in M.run_splits(one_split, range(a.splits), a.jobs) for r in part]
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    freq = {r["split"]: r["val_walking"] for r in rows if r["plan"] == "frequency"}
    out = [["frequency plan (no RL)", M.num(statistics.mean(freq.values())), "-"]]
    for lam in a.lam_list:
        r = [x for x in rows if x["plan"] == "rl_v2" and x["lam"] == lam]
        imp = [M.pct(freq[x["split"]], x["val_walking"]) for x in r]
        out.append([f"{lam:g}", M.num(statistics.mean(x["val_walking"] for x in r)),
                    f"{statistics.mean(imp):.1f}% ± {statistics.pstdev(imp):.1f}"])
    M.table(f"LAM validation - mean walking distance of {a.waves} validation waves of {a.orders} orders, {a.splits} splits",
            ["LAM", "Walking (m)", "Improvement vs frequency"], out)
    mean = {l: statistics.mean(x["val_walking"] for x in rows if x["plan"] == "rl_v2" and x["lam"] == l) for l in a.lam_list}
    best = min(a.lam_list, key=mean.get)
    chosen = min(l for l in a.lam_list if mean[l] <= mean[best] * (1 + a.tol / 100))
    print(f"\nShortest mean walking distance: LAM = {best:g} ({mean[best]:.1f} m). The curve is flat above a certain value, so the "
          f"SMALLEST LAM within {a.tol}% of the best is selected: LAM = {chosen:g} ({mean[chosen]:.1f} m) "
          f"({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
