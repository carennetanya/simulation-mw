"""How the three example orders of the data set (Table 4.7 of the report) are picked with single order picking and
with batch picking (FCFS batching, 4 orders per batch).

Split 0, frequency-based storage, the 100-order test wave. Both cases are taken from the simulation itself
(manual_sim.simulate with trace): for single order picking the tour of the order, for batch picking the batch that
contains the order. Walking distances include the walk back from the packing station to the order start station.

python pick_examples.py > results/txt/out_pick_examples.txt
"""
import argparse
from dataclasses import replace
from types import SimpleNamespace

import manual_sim as M
import wh_sim as W

POSITIONS = (1, 40, 31)            # positions in the wave of the three example orders (Table 4.7): 2, 5 and 15 SKUs


def tour_m(lay, walk, e):
    cells = [e["start_pos"]]
    for c in list(e["route"]) + [walk.svc[e["station"]]]:
        cells += walk.path(cells[-1], c)[1:]
    cells += walk.path(cells[-1], walk.start)[1:]                  # walk back to the order start station
    return sum(lay.step_m(a, b) for a, b in zip(cells, cells[1:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="archive/order_products__train.csv")
    ap.add_argument("--products", default="archive/products.csv")
    M.add_picking_args(ap)
    a = ap.parse_args()
    a.synthetic = False
    mc = M.mcfg_from_args(a)
    ctx = M.Ctx(M.load_data(a), mc, SimpleNamespace(split_seed=0))
    lay, walk = ctx.lay, ctx.walk
    skus, train, test = ctx.split(100, 0)
    asg = W.assign_frequency(skus, ctx.slots, train)
    tr_b, tr_s = [], []
    mb = M.simulate(walk, mc, asg, test, batching="fcfs", seq="fcfs", trace=tr_b)
    ms = M.simulate(walk, replace(mc, batch_items=0, batch_orders=1), asg, test, batching="fcfs", seq="fcfs", trace=tr_s)

    print("Split 0, frequency-based storage, test wave of 100 orders. Distances include the walk back.")
    print(f"Whole wave: single order picking {len(tr_s)} tours, {ms['walk_m']:.1f} m | "
          f"batch picking (FCFS, 4 orders) {len(tr_b)} tours, {mb['walk_m']:.1f} m\n")
    print(f"{'Pos.':>4} {'SKUs':>4} | {'single: stops':>13} {'m':>6} | {'batch':>5} {'orders of the batch (positions)':<32} "
          f"{'SKUs':>4} {'stops':>5} {'m':>6} {'m per order':>11}")
    for pos in POSITIONS:
        o = pos - 1
        es = next(e for e in tr_s if e["orders"] == [o])
        eb = next(e for e in tr_b if o in e["orders"])
        Ls, Lb = tour_m(lay, walk, es), tour_m(lay, walk, eb)
        members = ", ".join(str(i + 1) for i in eb["orders"])
        print(f"{pos:>4} {len(test[o]):>4} | {len(es['route']):>13} {Ls:>6.1f} | {eb['batch'] + 1:>5} {members:<32} "
              f"{len(eb['skus']):>4} {len(eb['route']):>5} {Lb:>6.1f} {Lb / len(eb['orders']):>11.1f}")


if __name__ == "__main__":
    main()
