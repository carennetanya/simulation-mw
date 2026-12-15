"""Worked example for the report: the same four orders picked by single order picking and by batch picking.

The first four orders of the test wave of split 0 (frequency-based storage) are taken from the real simulation
(manual_sim.simulate with trace). With single order picking every order is one tour (4 tours); with FCFS batching the
four orders form batch 1 and are picked in one tour. The script prints the tours (pick stops, SKUs, walking distance)
and draws them on the layout.

python single_vs_batch_example.py > results/txt/out_single_vs_batch.txt     (figure: figures/fig_single_vs_batch.png)
"""
import argparse
from dataclasses import replace
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import manual_sim as M
import wh_sim as W

OCOL = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]


def full_path(walk, e):
    """cells of a tour: order start station -> pick stops (in TSP order) -> packing station"""
    cells = [e["start_pos"]]
    for c in list(e["route"]) + [walk.svc[e["station"]]]:
        cells += walk.path(cells[-1], c)[1:]
    return cells


def length(lay, cells):
    return sum(lay.step_m(a, b) for a, b in zip(cells, cells[1:]))


def draw_layout(ax, ctx):
    lay, walk = ctx.lay, ctx.walk
    cw, ch = lay.cell_dim()
    for c in walk.nb:
        x, z = lay.pt(c)
        ax.add_patch(Rectangle((x - cw / 2, z - ch / 2), cw, ch, fc="#f2f2f2", ec="#e0e0e0", lw=0.3, zorder=0))
    for q in lay.sections:
        g = lay.geom(q)
        ax.add_patch(Rectangle((g["cx"] - g["sx"] / 2, g["cz"] - g["sz"] / 2), g["sx"], g["sz"],
                               fc="#d9d9d9", ec="#8c8c8c", lw=0.4, zorder=1))
    for cell, col, txt in ((walk.start, "#2ecc71", "order start"), (walk.svc[0], "#e74c3c", "packing")):
        x, z = lay.pt(cell)
        ax.add_patch(Rectangle((x - 0.25, z - 0.2), 0.5, 0.4, fc=col, ec="black", zorder=6))
        ax.text(x, z - 0.4, txt, ha="center", va="top", fontsize=8)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_tour(ax, lay, cells, stops, col, off):
    xs, zs = zip(*[lay.pt(c) for c in cells])
    ax.plot([x + off for x in xs], [z + off for z in zs], "-", color=col, lw=1.6, alpha=0.9, zorder=4)
    for c in stops:
        x, z = lay.pt(c)
        ax.plot(x + off, z + off, "o", ms=6, mfc=col, mec="black", mew=0.6, zorder=5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="archive/order_products__train.csv")
    ap.add_argument("--products", default="archive/products.csv")
    ap.add_argument("--out", default="figures/fig_single_vs_batch.png")
    M.add_picking_args(ap)
    a = ap.parse_args()
    a.synthetic = False
    mc = M.mcfg_from_args(a)
    ctx = M.Ctx(M.load_data(a), mc, SimpleNamespace(split_seed=0))
    lay, walk = ctx.lay, ctx.walk
    skus, train, test = ctx.split(100, 0)
    asg = W.assign_frequency(skus, ctx.slots, train)

    tr_b, tr_s = [], []
    M.simulate(walk, mc, asg, test, batching="fcfs", seq="fcfs", trace=tr_b)
    M.simulate(walk, replace(mc, batch_items=0, batch_orders=1), asg, test, batching="fcfs", seq="fcfs", trace=tr_s)
    batch = next(e for e in tr_b if e["batch"] == 0)
    orders = batch["orders"]
    singles = [next(e for e in tr_s if e["orders"] == [o]) for o in orders]
    back = length(lay, walk.path(walk.svc[0], walk.start))

    print("Split 0, frequency-based storage, the first four orders of the test wave")
    print(f"Walk back packing station -> order start station: {back:.1f} m (needed after every tour except a picker's last one)\n")
    print("SINGLE ORDER PICKING: one tour per order")
    tot_s, stops_s = 0.0, 0
    for i, e in enumerate(singles):
        L = length(lay, full_path(walk, e))
        tot_s += L
        stops_s += len(e["route"])
        print(f"  tour {i + 1}: order {orders[i] + 1} ({len(test[orders[i]])} SKUs), {len(e['route'])} pick stops, "
              f"picker {e['picker'] + 1}, tour {L:.1f} m + walk back {back:.1f} m")
    print(f"  total: 4 tours, {stops_s} pick stops, tours {tot_s:.1f} m + 4 walks back {4 * back:.1f} m = {tot_s + 4 * back:.1f} m\n")
    Lb = length(lay, full_path(walk, batch))
    print("BATCH PICKING (FCFS batching, 4 orders per batch): one tour for the four orders")
    print(f"  batch 1: orders {', '.join(str(o + 1) for o in orders)}, {len(batch['skus'])} SKUs, {len(batch['route'])} pick stops "
          f"(SKUs of different orders in the same section share a stop), picker {batch['picker'] + 1}")
    print(f"  total: 1 tour, {Lb:.1f} m + 1 walk back {back:.1f} m = {Lb + back:.1f} m")
    # detail: every order line with its location and the position of its stop in the single tour and in the batch tour
    loc = {q["sec"]: f"{q['rack']}-{q['k'] + 1}" for q in lay.sections}
    stop_no = lambda e: {c: i + 1 for i, c in enumerate(e["route"])}
    bno = stop_no(batch)
    print("\nDETAIL (location = rack-section, level 1-3; stop = position of the pick stop in the tour)")
    print(f"{'Order':>5}  {'SKU (product name)':<42} {'Location':>8} {'Level':>5} {'Stop single':>11} {'Stop batch':>10}")
    for i, o in enumerate(orders):
        sno = stop_no(singles[i])
        for s_ in sorted(test[o], key=lambda x: (sno[asg[x].access], x)):
            sl = asg[s_]
            print(f"{o + 1:>5}  {s_[:42]:<42} {loc[sl.sec]:>8} {sl.level:>5} {sno[sl.access]:>11} {bno[sl.access]:>10}")
    saving = 1 - (Lb + back) / (tot_s + 4 * back)
    print(f"\nBatch picking walks {saving:.1%} less for these four orders.")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 6.2))
    for ax in (a1, a2):
        draw_layout(ax, ctx)
    for i, e in enumerate(singles):
        draw_tour(a1, lay, full_path(walk, e), e["route"], OCOL[i], (i - 1.5) * 0.06)
    a1.set_title(f"(a) Single order picking: 4 tours, {stops_s} pick stops,\n{tot_s + 4 * back:.0f} m with the walks back", fontsize=10)
    draw_tour(a2, lay, full_path(walk, batch), batch["route"], "#000000", 0)
    a2.set_title(f"(b) Batch picking: the same 4 orders in 1 tour, {len(batch['route'])} pick stops,\n"
                 f"{Lb + back:.0f} m with the walk back", fontsize=10)
    leg = [Line2D([], [], color=OCOL[i], lw=2, marker="o", mec="black", label=f"order {orders[i] + 1} ({len(test[orders[i]])} SKUs)")
           for i in range(4)] + [Line2D([], [], color="black", lw=2, marker="o", label="batch 1 = orders 1 to 4")]
    fig.legend(handles=leg, loc="lower center", ncol=5, fontsize=8.5, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    fig.savefig(a.out, dpi=200)
    print(f"written {a.out}")


if __name__ == "__main__":
    main()
