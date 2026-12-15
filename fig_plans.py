# -*- coding: utf-8 -*-
"""
fig_plans.py - figures of the report drawn from the simulation (top view, split 0, the same 100 test orders):
  fig_plans.png   : where every storage plan puts the SKUs (section colour = most frequent SKU class in the section)
  fig_traffic.png : how often the pickers walk over every aisle cell under every plan (batch picking, FCFS batching)
  fig_k.png       : choice of the number of clusters k (from choose_k_runs.csv) and of the co-purchase weight lambda of RL v2 (from lam_validation_runs.csv)

Example:
    python fig_plans.py
"""
import argparse
import csv
import statistics
from collections import defaultdict
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle, Patch

import manual_sim as M
import rl2
import rl_storage as R1
import studies20 as S
import visual_manual as V
import wh_sim as W

FCOL = ["#c0392b", "#e67e22", "#f1c40f", "#7fb3d5", "#2e86c1"]
NAMES = [("random", "(a) Random"), ("frequency", "(b) Frequency-based"), ("cluster", "(c) Data mining (k* clusters)"),
         ("rl_v1", "(d) RL v1"), ("rl_v2", "(e) RL v2")]


def draw_base(ax, lay, walk, sec_col, cell_val=None, vmax=1):
    cw, ch = lay.cell_dim()
    cmap = plt.get_cmap("YlOrRd")
    for c in walk.nb:
        x, z = lay.pt(c)
        v = (cell_val or {}).get(c, 0)
        fc = "#eeeeee" if v == 0 else cmap(0.15 + 0.85 * min(1.0, v / vmax))
        ax.add_patch(Rectangle((x - cw / 2, z - ch / 2), cw, ch, fc=fc, ec="none", zorder=0))
    for q in lay.sections:
        g = lay.geom(q)
        ax.add_patch(Rectangle((g["cx"] - g["sx"] / 2, g["cz"] - g["sz"] / 2), g["sx"], g["sz"],
                               fc=sec_col(q["sec"]), ec="#555555", lw=0.4, zorder=1))
    for cell, col in ((walk.start, "#2ecc71"), (walk.svc[0], "#e74c3c")):
        x, z = lay.pt(cell)
        ax.add_patch(Rectangle((x - 0.25, z - 0.2), 0.5, 0.4, fc=col, ec="black", zorder=3))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.autoscale_view()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="archive/order_products__train.csv")
    ap.add_argument("--products", default="archive/products.csv")
    ap.add_argument("--orders", type=int, default=100)
    M.add_picking_args(ap)
    a = ap.parse_args()
    a.synthetic = False
    ctx = M.Ctx(M.load_data(a), M.mcfg_from_args(a), SimpleNamespace(split_seed=0))
    S._WALK["w"] = ctx.walk
    lay, walk = ctx.lay, ctx.walk
    V.LAY = lay
    skus, train, test = ctx.split(a.orders, 0)
    secs, slots_of, D, dst, _ = R1.section_tables(ctx)
    sidx = {s: k for k, s in enumerate(secs)}
    fasg = W.assign_frequency(skus, ctx.slots, train)
    casg, _ = M.cluster_plan(ctx, skus, train)
    v1, _, _ = R1.train_rl(skus, train, ctx, episodes=4000, seed=0, verbose=False)
    f, C = rl2.dense_stats(skus, train)
    s, _, _ = rl2.train_improve(f, C, D, dst, np.array([sidx[fasg[x].sec] for x in skus]), lam=S.LAM, seed=0)
    plans = {"random": W.assign_random(skus, ctx.slots, 1000), "frequency": fasg, "cluster": casg, "rl_v1": v1,
             "rl_v2": rl2.to_assignment(s, skus, f, secs, slots_of)}
    freq = W.sku_frequency(train)
    rank = sorted(skus, key=lambda x: (-freq.get(x, 0), x))
    fclass = {x: min(4, r * 5 // len(skus)) for r, x in enumerate(rank)}

    traffic, metrics = {}, {}
    for m, asg in plans.items():
        trace = []
        metrics[m] = M.simulate(walk, ctx.mcfg, asg, test, trace=trace)
        tl = V.build_timelines(ctx, ctx.mcfg, trace, asg)
        traffic[m] = V.traffic_counts(tl)
    vmax = max(max(t.values()) for t in traffic.values())

    for fname, with_traffic in (("figures/fig_plans.png", False), ("figures/fig_traffic.png", True)):
        fig, axs = plt.subplots(2, 3, figsize=(13, 9))
        for ax, (m, title) in zip(axs.flat, NAMES):
            cls = defaultdict(lambda: 4)
            for x, sl in plans[m].items():
                cls[sl.sec] = min(cls[sl.sec], fclass[x])
            draw_base(ax, lay, walk, lambda sec: FCOL[cls[sec]], traffic[m] if with_traffic else None, vmax)
            ax.set_title(f"{title}\nwalking {metrics[m]['walk_m']:.0f} m", fontsize=10)
        axs.flat[5].axis("off")
        leg = [Patch(fc=FCOL[i], ec="#555555", label=f"class {i + 1}" + (" (20% most frequent SKUs)" if i == 0 else
                                                                         " (20% least frequent SKUs)" if i == 4 else ""))
               for i in range(5)]
        leg += [Patch(fc="#2ecc71", ec="k", label="order start station"), Patch(fc="#e74c3c", ec="k", label="packing station")]
        if with_traffic:
            leg += [Patch(fc="#eeeeee", label="aisle cell never used"),
                    Patch(fc=plt.get_cmap("YlOrRd")(0.3), label="aisle cell used rarely"),
                    Patch(fc=plt.get_cmap("YlOrRd")(1.0), label="aisle cell used most often")]
        axs.flat[5].legend(handles=leg, loc="center", fontsize=9, frameon=False,
                           title="Section colour = most frequent SKU in the section")
        fig.tight_layout()
        fig.savefig(fname, dpi=200)
        plt.close(fig)
        print("written", fname)

    # ---- choice of k and lambda
    fig, (a1, a3, a2) = plt.subplots(1, 3, figsize=(15, 4.3))
    rows = list(csv.DictReader(open("results/csv/choose_k_runs.csv")))
    lrows = list(csv.DictReader(open("results/csv/lam_validation_runs.csv")))
    fr = statistics.mean(float(r["val_walking"]) for r in lrows if r["plan"] == "frequency")
    ks = sorted({int(r["k"]) for r in rows})
    wv = [statistics.mean(float(r["val_walking"]) for r in rows if int(r["k"]) == k) for k in ks]
    iv = [statistics.mean(float(r["copurchase_inside_pct"]) for r in rows if int(r["k"]) == k) for k in ks]
    gv = [statistics.mean(float(r["largest"]) for r in rows if int(r["k"]) == k) for k in ks]
    ksel = M.K_STAR
    a1.plot(ks, wv, "o-", color="#1f77b4", label="data mining (hierarchical)")
    a1.axhline(fr, ls="--", color="grey", label="frequency-based plan")
    a1.axvline(ksel, ls=":", color="k")
    a1.text(ksel, max(wv), f" k* = {ksel}", va="top")
    a1.set_xlabel("number of clusters k")
    a1.set_ylabel("mean walking distance of a validation wave (m)")
    a1.set_title("(a) Walking distance (20 splits, 10 validation waves)", fontsize=10)
    a1.legend(fontsize=8, loc="lower left")
    a3.plot(ks, iv, "o-", color="#d62728", label="co-purchases inside a cluster (%)")
    a3.axvline(ksel, ls=":", color="k")
    a3.set_xlabel("number of clusters k")
    a3.set_ylabel("co-purchases inside a cluster (%)", color="#d62728")
    b3 = a3.twinx()
    b3.plot(ks, gv, "s--", color="#9467bd", label="size of the largest cluster (SKUs)")
    b3.set_ylabel("size of the largest cluster (SKUs)", color="#9467bd")
    a3.set_title("(b) Structure of the clusters (fit orders)", fontsize=10)
    h1, l1 = a3.get_legend_handles_labels(); h2, l2 = b3.get_legend_handles_labels()
    a3.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    lams = sorted({float(r["lam"]) for r in lrows if r["plan"] == "rl_v2"})
    lv = [statistics.mean(float(r["val_walking"]) for r in lrows if r["plan"] == "rl_v2" and float(r["lam"]) == l) for l in lams]
    xs = list(range(len(lams)))
    a2.plot(xs, lv, "o-", color="#2ca02c", label="RL v2")
    a2.axhline(fr, ls="--", color="grey", label="frequency-based plan")
    a2.set_xticks(xs, [f"{l:g}" for l in lams])
    a2.set_xlabel("co-purchase weight \u03bb")
    a2.set_ylabel("mean walking distance of a validation wave (m)")
    a2.set_title("(c) Co-purchase weight \u03bb of RL v2", fontsize=10)
    a2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("figures/fig_k_lam.png", dpi=200)
    print("written figures/fig_k_lam.png")


if __name__ == "__main__":
    main()
