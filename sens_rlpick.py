# -*- coding: utf-8 -*-
"""
sens_rlpick.py - sensitivity of the RL sequencing rule of single order picking (rl_pick.py) to its reward weight and to
the number of training waves (episodes). One parameter is changed at a time; default w = 0.5, 300 waves.

Return of a wave:  G = -(w * tau_mean / tau_mean_FCFS + (1 - w) * tau_max / tau_max_FCFS)
    w = 1   -> only the average order completion time counts
    w = 0   -> only the makespan counts
Set-up: frequency-based storage, single order picking, 4 pickers, 100 test orders per wave, 20 splits; the rule is trained
on waves of TRAIN orders and evaluated on the TEST wave of the split (same as studies20.py).

Example:
    python sens_rlpick.py --splits 20 --jobs 4
"""
import argparse
import csv
import statistics
import time
from types import SimpleNamespace

import manual_sim as M
import rl_pick as RP
import wh_sim as W

DEFAULT = dict(w=0.5, episodes=300)
GRID = [("w", [0.0, 0.25, 0.5, 0.75, 1.0]), ("episodes", [100, 300, 600])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="archive/order_products__train.csv")
    ap.add_argument("--products", default="archive/products.csv")
    ap.add_argument("--splits", type=int, default=20)
    ap.add_argument("--orders", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=1, help="splits run in parallel processes")
    M.add_picking_args(ap)
    ap.add_argument("--out", default="results/csv/sens_rlpick_runs.csv")
    a = ap.parse_args()
    a.synthetic, a.split_seed = False, 0
    ctx = M.Ctx(M.load_data(a), M.mcfg_from_args(a), SimpleNamespace(split_seed=0))
    settings = []
    for name, values in GRID:
        for v in values:
            p = dict(DEFAULT, **{name: v})
            if p not in settings:
                settings.append(p)

    def one_split(sp):
        skus, train, test = ctx.split(a.orders, sp)
        fasg = W.assign_frequency(skus, ctx.slots, train)
        base = {sq: ctx.run("SENSPICK", sp, "frequency", fasg, test, single=True, seq=sq) for sq in ("fcfs", "spt")}
        out = []
        for p in settings:
            t = time.time()
            ag = RP.train(M.simulate, ctx.walk, ctx.mcfg, fasg, train, n_orders=a.orders, episodes=p["episodes"], seed=sp, w=p["w"])
            dt = time.time() - t
            r = ctx.run("SENSPICK", sp, "frequency", fasg, test, single=True, seq="rl", chooser=ag)
            out.append({"split": sp, **p, "train_s": dt, "makespan": r["makespan"], "avg_order_time": r["avg_order_time"],
                        "fcfs_makespan": base["fcfs"]["makespan"], "fcfs_order_time": base["fcfs"]["avg_order_time"],
                        "spt_makespan": base["spt"]["makespan"], "spt_order_time": base["spt"]["avg_order_time"]})
        print(f"split {sp} done", flush=True)
        return out

    t0 = time.time()
    rows = [r for part in M.run_splits(one_split, range(a.splits), a.jobs) for r in part]
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def sel(p):
        return [r for r in rows if r["w"] == p["w"] and r["episodes"] == p["episodes"]]
    out = []
    for name, values in GRID:
        for v in values:
            p = dict(DEFAULT, **{name: v})
            r = sel(p)
            mk = [M.pct(x["fcfs_makespan"], x["makespan"]) for x in r]
            ot = [M.pct(x["fcfs_order_time"], x["avg_order_time"]) for x in r]
            out.append([name, f"{v:g}", M.num(statistics.mean(x["makespan"] for x in r)), M.num(statistics.mean(x["avg_order_time"] for x in r)),
                        f"{statistics.mean(mk):.1f}% ± {statistics.pstdev(mk):.1f}",
                        M.fmt_p(M.paired_p([x["fcfs_makespan"] for x in r], [x["makespan"] for x in r])),
                        f"{statistics.mean(ot):.1f}% ± {statistics.pstdev(ot):.1f}",
                        M.fmt_p(M.paired_p([x["fcfs_order_time"] for x in r], [x["avg_order_time"] for x in r])),
                        f"{statistics.mean(x['train_s'] for x in r):.0f}"])
    r = sel(DEFAULT)
    out.append(["(FCFS)", "-", M.num(statistics.mean(x["fcfs_makespan"] for x in r)), M.num(statistics.mean(x["fcfs_order_time"] for x in r)),
                "-", "-", "-", "-", "-"])
    out.append(["(SPT)", "-", M.num(statistics.mean(x["spt_makespan"] for x in r)), M.num(statistics.mean(x["spt_order_time"] for x in r)),
                "-", "-", "-", "-", "-"])
    M.table(f"Sensitivity of the RL sequencing rule (single order picking, frequency storage, {a.splits} splits); default w = 0.5, 300 waves",
            ["Parameter", "Value", "Makespan", "Avg order time", "Makespan impr. vs FCFS", "p", "Order-time impr. vs FCFS", "p", "Training (s)"],
            out, "Improvements are reductions compared with single order picking in FCFS sequence (mean ± sd over the splits).")
    print(f"({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
