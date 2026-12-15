# -*- coding: utf-8 -*-
"""
snapshot.py - one picture of the running simulation (for the report): (a) top view of the warehouse at one moment of a
wave, with the position, the state and the remaining route of every picker, and (b) a Gantt chart of the whole wave
(what every picker does at every time step). The picture replays manual_sim.simulate (via visual_manual.build_timelines),
so it shows exactly the simulated wave and changes no result.

Example:
    python snapshot.py --storage frequency --batching fcfs --time 300 --out fig_snapshot.png
"""
import argparse
from collections import defaultdict
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D

import manual_sim as M
import studies20 as S
import visual_manual as V
import wh_sim as W

PCOL = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]
STATE = {"walk": ("walking to a stop", "#4e79a7"), "pick": ("picking", "#f28e2b"), "to_station": ("walking to packing", "#76b7b2"),
         "wait": ("waiting at packing", "#e15759"), "service": ("handing over at packing", "#59a14f"),
         "to_start": ("walking back", "#bab0ac"), "idle": ("idle", "#ffffff")}
FCOL = ["#c0392b", "#e67e22", "#f1c40f", "#7fb3d5", "#2e86c1"]          # frequency class 1 (top 20%) ... 5 (bottom 20%)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="archive/order_products__train.csv")
    ap.add_argument("--products", default="archive/products.csv")
    ap.add_argument("--storage", default="frequency", choices=["random", "frequency"])
    ap.add_argument("--batching", default="fcfs", choices=["fcfs", "similarity", "section", "optimized"])
    ap.add_argument("--single", action="store_true", help="single order picking (one order per tour)")
    ap.add_argument("--seq", default="fcfs", choices=["fcfs", "spt"])
    ap.add_argument("--orders", type=int, default=100)
    ap.add_argument("--time", type=int, default=300, help="time step shown in the top view")
    M.add_picking_args(ap)
    ap.add_argument("--out", default="figures/fig_snapshot.png")
    a = ap.parse_args()
    a.synthetic = False
    mc = M.mcfg_from_args(a)
    if a.single:
        from dataclasses import replace
        mc = replace(mc, batch_items=0, batch_orders=1)
        a.batching = "fcfs"
    ctx = M.Ctx(M.load_data(a), mc, SimpleNamespace(split_seed=0))
    S._WALK["w"] = ctx.walk
    lay, walk = ctx.lay, ctx.walk
    V.LAY = lay
    skus, train, test = ctx.split(a.orders, 0)
    asg = W.assign_frequency(skus, ctx.slots, train) if a.storage == "frequency" else W.assign_random(skus, ctx.slots, 1000)
    trace = []
    met = M.simulate(walk, mc, asg, test, batching=a.batching, seq=a.seq, trace=trace)
    TL = V.build_timelines(ctx, mc, trace, asg)
    T = min(a.time, TL["T_end"])

    freq = W.sku_frequency(train)
    rank = sorted(skus, key=lambda s: (-freq.get(s, 0), s))
    fclass = {s: min(4, r * 5 // len(skus)) for r, s in enumerate(rank)}
    sec_cls = defaultdict(lambda: 4)
    for s, sl in asg.items():
        sec_cls[sl.sec] = min(sec_cls[sl.sec], fclass[s])

    fig = plt.figure(figsize=(13, 7.6))
    ax = fig.add_axes([0.02, 0.25, 0.46, 0.70])
    cw, ch = lay.cell_dim()
    for c in walk.nb:
        x, z = lay.pt(c)
        ax.add_patch(Rectangle((x - cw / 2, z - ch / 2), cw, ch, fc="#f2f2f2", ec="#dddddd", lw=0.3, zorder=0))
    for q in lay.sections:
        g = lay.geom(q)
        ax.add_patch(Rectangle((g["cx"] - g["sx"] / 2, g["cz"] - g["sz"] / 2), g["sx"], g["sz"],
                               fc=FCOL[sec_cls[q["sec"]]], ec="#555555", lw=0.5, alpha=0.85, zorder=1))
    racks = defaultdict(list)
    for q in lay.sections:
        racks[q.get("rack", "")].append(lay.geom(q))
    for r, gs in racks.items():
        cx = sum(g["cx"] for g in gs) / len(gs)
        cz = sum(g["cz"] for g in gs) / len(gs)
        ax.text(cx, cz, r, ha="center", va="center", fontsize=7, weight="bold", color="black", zorder=2)
    sx, sz = lay.pt(walk.start)
    ax.add_patch(Rectangle((sx - 0.25, sz - 0.2), 0.5, 0.4, fc="#2ecc71", ec="black", zorder=3))
    ax.text(sx, sz - 0.38, "order start", ha="center", fontsize=8)
    px, pz = lay.pt(walk.svc[0])
    ax.add_patch(Rectangle((px - 0.25, pz - 0.2), 0.5, 0.4, fc="#e74c3c", ec="black", zorder=3))
    ax.text(px, pz - 0.38, "packing", ha="center", fontsize=8)

    lines = []
    for p in range(TL["P"]):
        pos, st, b = TL["pos"][p][T], TL["st"][p][T], TL["bat"][p][T]
        col = PCOL[p % len(PCOL)]
        if b is not None:
            info = TL["batches"][b]
            rest = info["fp"][TL["pi"][p][T]:]
            if len(rest) > 1:
                xs, zs = zip(*[lay.pt(c) for c in rest])
                ax.plot(xs, zs, "--", color=col, lw=1.4, zorder=4)
            todo = [c for c in info["route"] if c in rest[1:]]
            for c in todo:
                x, z = lay.pt(c)
                ax.plot(x, z, "o", ms=5, mfc="white", mec=col, mew=1.5, zorder=5)
            picked = sum(1 for s in info["skus"] if info["pick_time"].get(s, 10 ** 9) <= T)
            lines.append(f"Picker {p + 1}: {STATE[st][0]}, batch {b + 1} (orders "
                         f"{', '.join(str(i + 1) for i in info['orders'])}), {picked}/{len(info['skus'])} SKUs picked")
        else:
            lines.append(f"Picker {p + 1}: {STATE[st][0]}")
        x, z = lay.pt(pos)
        ax.plot(x, z, "o", ms=11, color=col, mec="black", zorder=6)
        ax.text(x, z, str(p + 1), ha="center", va="center", fontsize=7, color="white", weight="bold", zorder=7)
    done = sum(1 for i, e in TL["order_end"].items() if e <= T)
    ax.set_title(f"(a) Top view at t = {T} steps: {done} of {len(test)} orders finished", fontsize=10)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.autoscale_view()
    leg = [Patch(fc=FCOL[i], ec="#555555", label=f"section with an SKU of frequency class {i + 1}") for i in (0, 2, 4)] + \
          [Line2D([], [], ls="--", color="k", label="remaining route of the batch"),
           Line2D([], [], ls="", marker="o", mfc="white", mec="k", label="pick stop still to visit")]
    fig.legend(handles=leg, loc="lower left", bbox_to_anchor=(0.03, 0.12), ncol=2, fontsize=7.5, frameon=False)
    fig.text(0.03, 0.01, "\n".join(lines), fontsize=8, va="bottom", family="monospace")

    ax2 = fig.add_axes([0.57, 0.22, 0.41, 0.68])
    for p in range(TL["P"]):
        st = TL["st"][p]
        t0 = 0
        for t in range(1, len(st) + 1):
            if t == len(st) or st[t] != st[t0]:
                if st[t0] != "idle":
                    ax2.barh(p + 1, t - t0, left=t0, color=STATE[st[t0]][1], height=0.6, lw=0)
                t0 = t
    ax2.axvline(T, color="black", lw=1, ls=":")
    ax2.text(T, TL["P"] + 0.55, f"t = {T}", ha="center", fontsize=8)
    ax2.set_yticks(range(1, TL["P"] + 1), [f"Picker {p + 1}" for p in range(TL["P"])])
    ax2.invert_yaxis()
    ax2.set_xlabel("time (steps)")
    ax2.set_xlim(0, TL["T_end"] * 1.02)
    pol = "single order picking" if a.single else f"batch picking, {mc.batch_orders} orders per batch, {a.batching.upper()} batching"
    ax2.set_title(f"(b) Activity of the pickers during the wave\n{pol}, {a.seq.upper()} sequence\n"
                  f"walking {met['walk_m']:.0f} m, makespan {met['makespan']} steps, avg. order completion time "
                  f"{met['avg_order_time']:.0f} steps", fontsize=9)
    ax2.legend(handles=[Patch(color=c, label=l) for k, (l, c) in STATE.items() if k != "idle"], loc="upper center",
               bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=7.5, frameon=False)
    fig.savefig(a.out, dpi=200)
    print(f"written {a.out}: makespan {met['makespan']}, walking {met['walk_m']:.1f} m")


if __name__ == "__main__":
    main()
