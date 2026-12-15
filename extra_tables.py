# -*- coding: utf-8 -*-
"""
extra_tables.py - extra tables from the stored runs (no new simulation).

Reads studies20_runs.csv and combined20_runs.csv and prints
  1. Table 4.4b: batching rules compared with FCFS batching (mean +- sd and p for walking, makespan, order time)
  2. p-values for Tables 4.6 and 4.7: every storage plan against random storage under the SAME picking policy
  3. Table 4.9 with the new baseline: random storage + single order picking with FCFS sequence
Improvement = percentage reduction per split (positive = better), mean +- sd over the splits (sd with divisor n);
p = two-sided paired t-test over the splits. Random storage = mean of its random layouts in every split.

Run after studies20.py and combined20.py:
    python extra_tables.py > extra_tables_out.txt
"""
import argparse
import csv
import statistics
from collections import defaultdict

from scipy import stats

MEASURES = [("walk_m", "Walking"), ("makespan", "Makespan"), ("avg_order_time", "Order time")]


def load(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def per_split(rows, **cond):
    """-> {split: {measure: mean over the rows of this split}} for the rows that match cond."""
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if all(r.get(k, "") == v for k, v in cond.items()):
            for m, _ in MEASURES:
                acc[int(r["split"])][m].append(float(r[m]))
    return {s: {m: statistics.mean(v) for m, v in d.items()} for s, d in acc.items()}


def compare(x, ref, m):
    """-> (mean value of x, improvement mean, sd, p) of measure m, paired over the common splits."""
    sp = sorted(set(x) & set(ref))
    if len(sp) < 2:
        return None
    a = [x[s][m] for s in sp]
    b = [ref[s][m] for s in sp]
    imp = [(bb - aa) / bb * 100 for aa, bb in zip(a, b)]
    p = stats.ttest_rel(a, b).pvalue if any(aa != bb for aa, bb in zip(a, b)) else float("nan")
    return statistics.mean(a), statistics.mean(imp), statistics.pstdev(imp), p


def fmt_p(p):
    if p != p:
        return "-"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def row(label, x, ref):
    cells = [label]
    for m, _ in MEASURES:
        c = compare(x, ref, m)
        if c is None:
            cells += ["-", "-", "-"]
        else:
            v, im, sd, p = c
            cells += [f"{v:,.1f}", f"{im:.1f}% ± {sd:.1f}", fmt_p(p)]
    print(" | ".join(cells))


def header(first):
    cols = [first]
    for _, name in MEASURES:
        cols += [name, f"{name} impr.", "p"]
    print(" | ".join(cols))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--studies", default="results/csv/studies20_runs.csv")
    ap.add_argument("--combined", default="results/csv/combined20_runs.csv")
    a = ap.parse_args()
    S = load(a.studies)
    C = load(a.combined)

    # 1. Table 4.4b
    print("\n== Table 4.4b  Batching rules vs FCFS batching (frequency storage, Q2) ==")
    header("Batching")
    ref = per_split(S, study="Q2", strategy="frequency", picking="batch", batching="fcfs")
    for bt in ("fcfs", "similarity", "section", "optimized"):
        row(bt, per_split(S, study="Q2", strategy="frequency", picking="batch", batching=bt), ref)
    print("Batch FCFS vs single order FCFS:")
    row("batch fcfs", ref, per_split(S, study="Q2", strategy="frequency", picking="single", seq="fcfs"))

    # 2. p-values for Tables 4.6 and 4.7
    print("\n== p-values for Tables 4.6 / 4.7: storage plan vs random storage, same picking policy (Q3) ==")
    policies = [("single", "fcfs", "fcfs"), ("single", "fcfs", "spt"), ("single", "fcfs", "rl"),
                ("batch", "fcfs", ""), ("batch", "similarity", ""), ("batch", "section", ""), ("batch", "optimized", "")]
    strategies = sorted({r["strategy"] for r in S if r["study"] == "Q3"} - {"random"})
    for pk, bt, sq in policies:
        label = f"{pk} {sq}" if pk == "single" else f"batch {bt}"
        print(f"\n-- {label} --")
        header("Storage")
        ref = per_split(S, study="Q3", strategy="random", picking=pk, batching=bt, seq=sq)
        for st in strategies:
            row(st, per_split(S, study="Q3", strategy=st, picking=pk, batching=bt, seq=sq), ref)

    # 3. Table 4.9 with the new baseline
    print("\n== Table 4.9  Overall effect vs random storage + single order picking, FCFS sequence ==")
    base = per_split(S, study="Q3", strategy="random", picking="single", batching="fcfs", seq="fcfs")
    header("Storage + configuration")
    row("random + single FCFS (baseline)", base, base)
    names = {("fcfs", "dynamic", "fcfs"): "A", ("fcfs", "dynamic", "spt"): "B", ("optimized", "dynamic", "fcfs"): "C",
             ("optimized", "dynamic", "spt"): "D", ("optimized", "static", "spt"): "E"}
    for st in ("random", "cluster", "rl_v2"):
        for (bt, asg, sq), cfg in names.items():
            x = per_split(C, strategy=st, batching=bt, assign=asg, seq=sq)
            if x:
                row(f"{st} + {cfg}", x, base)


if __name__ == "__main__":
    main()
