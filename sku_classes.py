"""Frequency classes and data-mining clusters of the 546 SKUs (split 0).

Two different groupings of the SKUs are used in the report:
  - frequency class 1-5: the SKUs are ranked by their frequency in the 48,000 training orders and cut into five
    classes of 20% each (class 1 = the 20% most frequent SKUs). These classes are the five colours of Figures 4.3
    and 4.4; they are only used to draw the plans.
  - data-mining cluster 1-5: hierarchical average-linkage clustering on the Jaccard co-purchase similarity with
    k = K_STAR (= 5), the clusters that the data-mining storage plan keeps together (Section 3.3.3).
This script prints a summary of both groupings and writes the full list of the 546 SKUs to a CSV file.

python sku_classes.py > results/txt/out_sku_classes.txt      (also writes results/csv/sku_classes.csv)
"""
import csv
import os
from types import SimpleNamespace

import manual_sim as M
import wh_sim as W

N_CLASS = 5


def main():
    a = SimpleNamespace(synthetic=False, dataset="archive/order_products__train.csv", products="archive/products.csv")
    orders = M.load_data(a)
    skus, train, test = W.split_orders(orders, 100, 0)        # split 0, as in Figures 4.3 and 4.4
    n = len(train)
    clusters_k, f = W.cluster_skus_k(skus, train, [M.K_STAR])
    clusters = clusters_k[M.K_STAR]
    # number the clusters in the order in which the placement rule places them (most popular first)
    clusters = sorted(clusters, key=lambda c: (-sum(f[s] for s in c) / len(c), -len(c), sorted(c)[0]))
    cl_of = {s: i + 1 for i, c in enumerate(clusters) for s in c}

    rank = sorted(skus, key=lambda x: (-f.get(x, 0), x))
    cls_of = {x: min(N_CLASS - 1, r * N_CLASS // len(skus)) + 1 for r, x in enumerate(rank)}
    lines = sum(f.get(x, 0) for x in skus)

    print(f"Split 0: frequencies counted in the {n:,} training orders ({lines:,} order lines of the 546 SKUs)")
    print()
    print("FREQUENCY CLASSES (colours of Figures 4.3 and 4.4)")
    print(f"{'Class':>5} | {'Ranks':>9} | {'SKUs':>4} | {'Orders per SKU (min-max)':>24} | {'Share of order lines':>20} | Most frequent SKUs")
    for c in range(1, N_CLASS + 1):
        mem = [x for x in rank if cls_of[x] == c]
        r0, r1 = rank.index(mem[0]) + 1, rank.index(mem[-1]) + 1
        fr = [f[x] for x in mem]
        share = 100 * sum(fr) / lines
        print(f"{c:>5} | {r0:>4}-{r1:<4} | {len(mem):>4} | {min(fr):>11,} - {max(fr):<10,} | {share:>19.1f}% | "
              + "; ".join(mem[:3]))
    print()
    print(f"DATA-MINING CLUSTERS (hierarchical, average linkage, Jaccard, k = {M.K_STAR})")
    print(f"{'Cluster':>7} | {'SKUs':>4} | {'Sections':>8} | {'Mean orders per SKU':>19} | "
          f"{'SKUs in class 1/2/3/4/5':>23} | Most frequent SKUs of the cluster")
    for i, c in enumerate(clusters, 1):
        mem = sorted(c, key=lambda x: (-f[x], x))
        cc = [sum(1 for x in mem if cls_of[x] == k) for k in range(1, N_CLASS + 1)]
        print(f"{i:>7} | {len(mem):>4} | {len(mem) / 6:>8.1f} | {sum(f[x] for x in mem) / len(mem):>19.1f} | "
              f"{'/'.join(map(str, cc)):>23} | " + "; ".join(mem[:5]))
    print()
    print("SKUs of the small clusters (all clusters except the largest):")
    big = max(range(len(clusters)), key=lambda i: len(clusters[i]))
    for i, c in enumerate(clusters, 1):
        if i - 1 == big:
            continue
        mem = sorted(c, key=lambda x: (-f[x], x))
        print(f"  cluster {i} ({len(mem)} SKUs): " + "; ".join(mem))

    os.makedirs("results/csv", exist_ok=True)
    with open("results/csv/sku_classes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["rank", "sku", "orders_train", "share_of_orders_pct", "frequency_class", "cluster"])
        for r, x in enumerate(rank, 1):
            w.writerow([r, x, f.get(x, 0), f"{100 * f.get(x, 0) / n:.2f}", cls_of[x], cl_of[x]])
    print()
    print("written results/csv/sku_classes.csv (546 SKUs: rank, name, orders, share, class, cluster)")


if __name__ == "__main__":
    main()
