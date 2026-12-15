"""Shows what one simulated wave looks like: the 100 test orders of a split (default: split 0).

The simulation does not pick all 60,000 orders at once. In every split the orders are shuffled,
80% (48,000) become training orders (used to build the storage plans, e.g. the frequency of every SKU)
and the first 100 of the remaining 12,000 test orders form the test wave that is picked in the simulation.
This script rebuilds that wave with the original Instacart order_id and prints
  - a summary of the wave (orders, order lines, SKUs per order, distinct SKUs),
  - three example orders (small, median and large) with, for every SKU, its frequency in the
    48,000 training orders of the split (the value the frequency-based plan uses) and in the wave.

python wave_examples.py [--split 0] > results/txt/out_wave_examples.txt
"""
import argparse
import csv
import os
import random
import statistics
from collections import Counter, defaultdict


def load_with_ids(products_csv, order_products_csv, n_sku=546, max_orders=60000):
    """same selection as instacart_patch.load_instacart, but keeps order_id and product_id"""
    name = {}
    with open(products_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name[row["product_id"]] = row["product_name"].strip()
    cnt = Counter()
    with open(order_products_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cnt[row["product_id"]] += 1
    top = {pid for pid, _ in cnt.most_common(n_sku)}
    tx = defaultdict(set)
    with open(order_products_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["product_id"] in top:
                tx[int(row["order_id"])].add(row["product_id"])
    orders = [(oid, sorted(v, key=int)) for oid, v in sorted(tx.items()) if v][:max_orders]
    return orders, name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--orders", type=int, default=100)
    a = ap.parse_args()
    orders, name = load_with_ids(os.path.join("archive", "products.csv"), os.path.join("archive", "order_products__train.csv"))
    idx = list(range(len(orders)))
    random.Random(a.split).shuffle(idx)                  # the same shuffle as wh_sim.split_orders (split seed = split number)
    n_train = int(0.8 * len(idx))
    train = [orders[i] for i in idx[:n_train]]
    wave = [orders[i] for i in idx[n_train:]][:a.orders]
    ftrain = Counter(p for _, o in train for p in o)
    fwave = Counter(p for _, o in wave for p in o)
    sizes = [len(o) for _, o in wave]
    print(f"Split {a.split}: {len(orders):,} orders -> {len(train):,} training orders, {len(orders) - len(train):,} test orders; "
          f"test wave = first {len(wave)} test orders")
    print(f"Order lines in the wave: {sum(sizes)} | SKUs per order: mean {statistics.mean(sizes):.2f}, median "
          f"{statistics.median(sizes):g}, min {min(sizes)}, max {max(sizes)} | distinct SKUs in the wave: {len(fwave)} of 546")
    print(f"Batches of 4 orders: {len(wave) // 4} (batch picking) | tours: {len(wave)} (single order picking)")
    print()
    by_size = sorted(range(len(wave)), key=lambda i: (sizes[i], i))
    small = next(i for i in by_size if sizes[i] == 2) if 2 in sizes else by_size[0]
    med = by_size[len(by_size) // 2]
    large = by_size[-1]
    print("Position = place of the order in the wave (1 = released first). Freq. train = number of the 48,000 training orders")
    print("that contain the SKU (used by the frequency-based plan); freq. wave = number of the 100 wave orders that contain it.")
    print(f"{'Pos.':>4}  {'order_id':>8}  {'Line':>4}  {'SKU code':>8}  {'SKU (product name)':<45}  {'Freq. train':>11}  {'Freq. wave':>10}")
    for i in sorted({small, med, large}):
        oid, o = wave[i]
        for j, p in enumerate(o, 1):
            print(f"{(i + 1) if j == 1 else '':>4}  {oid if j == 1 else '':>8}  {j:>4}  {p:>8}  {name[p][:45]:<45}  {ftrain[p]:>11,}  {fwave[p]:>10}")


if __name__ == "__main__":
    main()
