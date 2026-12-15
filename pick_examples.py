"""The 100-order test wave of split 0 as it is picked with single order picking and with batch picking.

Single order picking: every order is one tour (100 tours). The script prints the number of SKUs and pick stops per tour
(minimum, maximum, mean) and how many tours have 1, 2, 3, ... SKUs.
Batch picking (FCFS batching, 4 orders per batch): 25 batches. For every batch the script prints its orders (positions in
the wave), the number of SKUs of each order (minimum and maximum), the SKUs of the batch and its pick stops.
Both are taken from the simulation itself (manual_sim.simulate with trace), frequency-based storage.

python pick_examples.py > results/txt/out_pick_examples.txt
"""
import argparse
import statistics
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import manual_sim as M
import wh_sim as W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="archive/order_products__train.csv")
    ap.add_argument("--products", default="archive/products.csv")
    M.add_picking_args(ap)
    a = ap.parse_args()
    a.synthetic = False
    mc = M.mcfg_from_args(a)
    ctx = M.Ctx(M.load_data(a), mc, SimpleNamespace(split_seed=0))
    skus, train, test = ctx.split(100, 0)
    asg = W.assign_frequency(skus, ctx.slots, train)
    tr_b, tr_s = [], []
    mb = M.simulate(ctx.walk, mc, asg, test, batching="fcfs", seq="fcfs", trace=tr_b)
    ms = M.simulate(ctx.walk, replace(mc, batch_items=0, batch_orders=1), asg, test, batching="fcfs", seq="fcfs", trace=tr_s)
    n = [len(o) for o in test]

    print("SINGLE ORDER PICKING - split 0, 100 test orders, frequency-based storage")
    sk = [len(e["skus"]) for e in tr_s]
    st = [len(e["route"]) for e in tr_s]
    print(f"tours {len(tr_s)} | orders per tour 1 | SKUs per tour: min {min(sk)}, max {max(sk)}, mean {statistics.mean(sk):.2f}, "
          f"median {statistics.median(sk):g} | pick stops per tour: min {min(st)}, max {max(st)}, mean {statistics.mean(st):.2f} | "
          f"order lines {sum(sk)} | walking {ms['walk_m']:.1f} m")
    c = Counter(sk)
    groups = [(1, 1), (2, 2), (3, 3), (4, 5), (6, 10), (11, 15), (16, 99)]
    for lo, hi in groups:
        k = sum(v for s, v in c.items() if lo <= s <= hi)
        if k:
            print(f"  tours with {lo if lo == hi else f'{lo}-{hi}'} SKUs: {k}")

    print("\nBATCH PICKING - FCFS batching, 4 orders per batch, same wave")
    print(f"{'Batch':>5}  {'orders (positions)':<18} {'SKUs per order':<16} {'min':>3} {'max':>3} {'lines':>5} {'SKUs':>4} {'stops':>5}")
    bs, bl, bst = [], [], []
    for e in sorted(tr_b, key=lambda e: e["batch"]):
        o = e["orders"]
        per = [n[i] for i in o]
        bs.append(len(e["skus"])); bl.append(sum(per)); bst.append(len(e["route"]))
        print(f"{e['batch'] + 1:>5}  {'-'.join([str(o[0] + 1), str(o[-1] + 1)]):<18} {', '.join(map(str, per)):<16} "
              f"{min(per):>3} {max(per):>3} {sum(per):>5} {len(e['skus']):>4} {len(e['route']):>5}")
    print(f"batches {len(tr_b)} | orders per batch 4 | SKUs per order: min {min(n)}, max {max(n)} | order lines per batch: "
          f"min {min(bl)}, max {max(bl)}, mean {statistics.mean(bl):.2f} | different SKUs per batch: min {min(bs)}, max {max(bs)}, "
          f"mean {statistics.mean(bs):.2f} | pick stops per batch: min {min(bst)}, max {max(bst)}, mean {statistics.mean(bst):.2f} | "
          f"walking {mb['walk_m']:.1f} m")
    print("lines = order lines of the 4 orders; SKUs = different SKUs (an SKU in two orders of the batch is counted once)")


if __name__ == "__main__":
    main()
