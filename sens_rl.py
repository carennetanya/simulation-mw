# -*- coding: utf-8 -*-
"""
sens_rl.py - sensitivity of RL v2 storage to its Q-learning parameters (one parameter changed at a time).

Default: alpha = 0.1, gamma = 0.5, eps0 = 0.3 (-> 0.02).  For every split, RL v2 is trained on the TRAIN orders with
each setting and evaluated on the same 100 test orders as in studies20.py (FCFS batching, dynamic assignment,
FCFS sequence).  Reported: walking distance and makespan, improvement over the frequency plan, and the paired t-test
against the default setting.

Example:
    python sens_rl.py --splits 20 --jobs 4
"""
import argparse
import csv
import statistics
from types import SimpleNamespace

import numpy as np

import manual_sim as M
import rl2
import rl_storage as R1
import studies20 as S   # patches the batching rules, same set-up as studies20.py; S.LAM = validated pair weight
import wh_sim as W

DEFAULT = dict(alpha=0.1, gamma=0.5, eps0=0.3)
GRID = [("gamma", [0.1, 0.3, 0.5, 0.7, 0.9]),
        ("alpha", [0.05, 0.1, 0.2, 0.5]),
        ("eps0", [0.1, 0.3, 0.5])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="archive/order_products__train.csv")
    ap.add_argument("--products", default="archive/products.csv")
    ap.add_argument("--splits", type=int, default=20)
    ap.add_argument("--orders", type=int, default=100)
    ap.add_argument("--lam", type=float, default=S.LAM)
    ap.add_argument("--jobs", type=int, default=1, help="splits run in parallel processes")
    M.add_picking_args(ap)
    ap.add_argument("--out", default="results/csv/sens_rl_runs.csv")
    a = ap.parse_args()
    a.synthetic, a.split_seed = False, 0
    data = M.load_data(a)
    ctx = M.Ctx(data, M.mcfg_from_args(a), SimpleNamespace(split_seed=0))
    secs, slots_of, D, dst, _cap = R1.section_tables(ctx)
    sidx = {s: k for k, s in enumerate(secs)}

    settings = []
    for name, values in GRID:
        for v in values:
            p = dict(DEFAULT)
            p[name] = v
            if p not in settings:
                settings.append(p)

    def one_split(sp):
        skus, train, test = ctx.split(a.orders, sp)
        fasg = W.assign_frequency(skus, ctx.slots, train)
        rf = ctx.run("SENS", sp, "frequency", fasg, test)
        f, C = rl2.dense_stats(skus, train)
        s0 = np.array([sidx[fasg[x].sec] for x in skus])
        out, rr = [], []
        for i, p in enumerate(settings):
            s, _, _ = rl2.train_improve(f, C, D, dst, s0, lam=a.lam, seed=sp,
                                        alpha=p["alpha"], gamma=p["gamma"], eps0=p["eps0"])
            r = ctx.run("SENS", sp, "rl_v2", rl2.to_assignment(s, skus, f, secs, slots_of), test)
            out.append(r)
            rr.append({"split": sp, **p, "walk_m": r["walk_m"], "makespan": r["makespan"],
                       "freq_walk_m": rf["walk_m"], "freq_makespan": rf["makespan"]})
        print(f"split {sp} done", flush=True)
        return rf, out, rr

    res = {i: [] for i in range(len(settings))}
    freq, rows = [], []
    for rf, out, rr in M.run_splits(one_split, range(a.splits), a.jobs):
        freq.append(rf)
        rows.extend(rr)
        for i, r in enumerate(out):
            res[i].append(r)

    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    d = settings.index(DEFAULT)
    print("\nSensitivity of RL v2 (one parameter changed at a time; default alpha=0.1, gamma=0.5, eps0=0.3)")
    print("Parameter | Value | Walking (m) | Walking impr. vs frequency | Makespan | p vs default (walking)")
    for name, values in GRID:
        for v in values:
            p = dict(DEFAULT)
            p[name] = v
            i = settings.index(p)
            wk = [r["walk_m"] for r in res[i]]
            imp = [M.pct(fr["walk_m"], r["walk_m"]) for fr, r in zip(freq, res[i])]
            pv = "-" if i == d else M.fmt_p(M.paired_p([r["walk_m"] for r in res[d]], wk))
            print(f"{name} | {v} | {statistics.mean(wk):.1f} | {statistics.mean(imp):.1f}% ± {statistics.pstdev(imp):.1f} | "
                  f"{statistics.mean(r['makespan'] for r in res[i]):.0f} | {pv}")


if __name__ == "__main__":
    main()
