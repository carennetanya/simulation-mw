# -*- coding: utf-8 -*-
"""
studies20.py - experiments of the report for MANUAL picking, every result is the mean over many splits.

Setting (fixed): P pickers (default 4) walk in the aisles of the real warehouse layout (order start station -> stops ->
packing station -> walk back), 100 test orders per wave, 4 orders per batch, 1 step = walking 1 grid cell.
Structure of the experiments (agreed with the professor): in every experiment ONE decision is varied, the others are fixed.

  Q1  STORAGE      which storage plan gives the shortest walking distance?
                   varied : random, frequency, data mining (hierarchical, k = 5/10/20 and k* chosen with choose_k.py),
                            K-means (Manhattan distance, k = 5/10/20), RL v1, RL v2
                   fixed  : batch picking with FCFS batching, dynamic assignment, FCFS sequence
  Q2  PICKING      which order picking policy is best?
                   fixed  : frequency-based storage
                   Q2a single order picking (one order per tour): FCFS vs SPT (shortest estimated TSP tour first) vs RL
                       (rl_pick.py: tabular Q-learning that chooses FCFS, SPT or LPT at every decision; trained on TRAIN orders)
                   Q2b batch picking: FCFS, similarity, section and optimized batching (dynamic assignment, FCFS sequence)
                   Q2c batch picking with FCFS batching: assignment (dynamic/static/balanced) x sequence (FCFS/SPT)
  Q3  INTEGRATED   storage x picking matrix: which combination is best?
                   storage: random, frequency, data mining (k validated), RL v1, RL v2
                   picking: single-FCFS, single-SPT, single-RL, batch-FCFS, batch-similarity, batch-section, batch-optimized
                            (dynamic assignment; batch rules with FCFS sequence)

A split = one random partition of all orders into TRAIN (80%, used to build the storage plans) and TEST (unseen orders
that are picked). Random storage = mean of 3 random layouts per split.
"""
import argparse
import csv
import statistics
import time
from collections import defaultdict
from types import SimpleNamespace

import numpy as np

import manual_sim as M
import rl2
import rl_pick as RP
import rl_storage as R1
from kmeans_plan import kmeans_clusters
import wh_sim as W

# --------------------------------------------------------------------------
# OPTIMIZED batching (Q3): start from the section batches, then swap orders between batches
# as long as the total estimated walking tour gets shorter.
# --------------------------------------------------------------------------
_orig_make_batches = M.make_batches
_WALK = {}


def est_tour(walk, cells):
    """nearest-neighbour estimate of the tour: ORDER START station -> all stops -> PACKING station (in steps).
    Same tour definition as the simulation (manual_sim.simulate), only the visiting order is found by nearest neighbour."""
    d = walk.d
    rem = set(cells)
    cur, tot = walk.start, 0
    while rem:
        nx = min(rem, key=lambda c: (d[(cur, c)], c))
        tot += d[(cur, nx)]
        rem.discard(nx)
        cur = nx
    return tot + walk.end_cost[cur]


def batches_optimized(walk, order_skus, slot_of, B, max_pass=4, cap=0):
    batches = [list(b) for b in _orig_make_batches(order_skus, slot_of, B, "section", cap=cap)]
    n_items = [len(set(o)) for o in order_skus]

    def fits(batch):          # item capacity (an order larger than the capacity stays alone in its batch)
        return cap <= 0 or len(batch) == 1 or sum(n_items[i] for i in batch) <= cap

    cells = [frozenset(slot_of[s].access for s in o) for o in order_skus]
    cache = {}

    def cost(batch):
        key = tuple(sorted(batch))
        if key not in cache:
            cache[key] = est_tour(walk, frozenset().union(*[cells[i] for i in batch]))
        return cache[key]

    for _ in range(max_pass):
        improved = False
        for a in range(len(batches)):
            for b in range(a + 1, len(batches)):
                for ia in range(len(batches[a])):
                    for ib in range(len(batches[b])):
                        A, Bb = batches[a], batches[b]
                        old = cost(A) + cost(Bb)
                        A2, B2 = list(A), list(Bb)
                        A2[ia], B2[ib] = Bb[ib], A[ia]
                        if fits(A2) and fits(B2) and cost(A2) + cost(B2) < old - 1e-9:
                            batches[a], batches[b] = A2, B2
                            improved = True
        if not improved:
            break
    return batches


def make_batches_patched(order_skus, slot_of, B, method, cap=0):
    if method == "optimized":
        return batches_optimized(_WALK["w"], order_skus, slot_of, B, cap=cap)
    return _orig_make_batches(order_skus, slot_of, B, method, cap=cap)


M.make_batches = make_batches_patched

# --------------------------------------------------------------------------
KEYS = ["walk_m", "walk_m_per_order", "makespan", "avg_order_time", "avg_batch_time", "station_wait",
        "avg_stops", "picker_util", "station_util", "batches"]


def avg(rr):
    return {k: statistics.mean(r[k] for r in rr) for k in KEYS}


def improvements(base, new, key):
    return [M.pct(b[key], n[key]) for b, n in zip(base, new)]

def fi(g):
    return f"{statistics.mean(g):.1f}% ± {statistics.pstdev(g):.1f}"     

def mean_key(lst, key):
    return statistics.mean(r[key] for r in lst)

LAM = 3.2      # pair weight of RL v2, chosen with lam_validation.py

# storage plans and picking policies of the experiments
ST = {"random": "Random", "frequency": "Frequency", "cluster": "Data mining (k validated)", "rl_v1": "RL v1", "rl_v2": "RL v2"}
PICK = {                                                       # picking policy -> keyword arguments of ctx.run
    "single-fcfs":      dict(single=True, seq="fcfs"),
    "single-spt":       dict(single=True, seq="spt"),
    "single-rl":        dict(single=True, seq="rl"),      # chooser (trained RL policy) is added per storage plan
    "batch-fcfs":       dict(batching="fcfs"),
    "batch-similarity": dict(batching="similarity"),
    "batch-section":    dict(batching="section"),
    "batch-optimized":  dict(batching="optimized"),
}
PICK_LABEL = {"single-fcfs": "Single order, FCFS", "single-spt": "Single order, SPT", "single-rl": "Single order, RL",
              "batch-fcfs": "Batch, FCFS", "batch-similarity": "Batch, similarity",
              "batch-section": "Batch, section", "batch-optimized": "Batch, optimized"}


def imp_cols(base, r, keys=("walk_m", "makespan", "avg_order_time")):
    """improvement (reduction, mean +- sd) and paired-t p value of every key: [impr, p, impr, p, ...]"""
    out = []
    for k in keys:
        out += [fi(improvements(base, r, k)), M.fmt_p(M.paired_p([x[k] for x in base], [x[k] for x in r]))]
    return out


G = {}


def one_split(sp):
    """all plans and simulations of one split (runs in its own process when --jobs > 1)."""
    ctx, a = G["ctx"], G["a"]
    secs, slots_of, D, dst, sidx = G["tables"]
    KS = M.K_GRID
    ctx.runs = []
    t0 = time.time()
    skus, train, test = ctx.split(a.orders, sp)
    fasg = W.assign_frequency(skus, ctx.slots, train)
    ck, fq = W.cluster_skus_k(skus, train, sorted(set(KS) | {M.K_STAR}))
    cl = {k: W.pack_clusters(ck[k], fq, ctx.slots) for k in KS}
    km = {k: W.pack_clusters(kmeans_clusters(skus, train, k, sp), fq, ctx.slots) for k in KS}   # k-means (Manhattan) comparison
    k_sel = M.K_STAR                                             # k* chosen once with choose_k.py on validation orders
    csel = W.pack_clusters(ck[k_sel], fq, ctx.slots)
    t = time.time()
    v1, _, _ = R1.train_rl(skus, train, ctx, episodes=a.v1_episodes, seed=sp, verbose=False)
    t_v1 = time.time() - t
    t = time.time()
    f, C = rl2.dense_stats(skus, train)
    s0 = np.array([sidx[fasg[x].sec] for x in skus])
    s, _, _ = rl2.train_improve(f, C, D, dst, s0, lam=a.lam, seed=sp)
    v2 = rl2.to_assignment(s, skus, f, secs, slots_of)
    t_v2 = time.time() - t
    rnd = [W.assign_random(skus, ctx.slots, 1000 + sd) for sd in range(a.seeds)]
    plans = {"frequency": fasg, "cluster": csel, "rl_v1": v1, "rl_v2": v2}
    agents, t_pick = {}, []                          # RL picking policy, trained per storage plan on the TRAIN orders of this split

    def kw_for(pk, key, asg):
        kw = dict(PICK[pk])
        if kw.get("seq") == "rl":
            if key not in agents:
                tt = time.time()
                agents[key] = RP.train(M.simulate, ctx.walk, ctx.mcfg, asg, train, n_orders=a.orders,
                                       episodes=a.rl_pick_episodes, seed=sp)
                t_pick.append(time.time() - tt)
            kw["chooser"] = agents[key]
        return kw
    t1 = time.time()
    Q1, Q2, Q2AS, Q3 = {}, {}, {}, {}
    # ---- Q1 : storage plans (batch picking: FCFS batching, dynamic assignment, FCFS sequence)
    Q1["random"] = avg([ctx.run("Q1", sp, "random", r, test) for r in rnd])
    Q1["frequency"] = ctx.run("Q1", sp, "frequency", fasg, test)
    for k in KS:
        Q1[f"k{k}"] = ctx.run("Q1", sp, f"cluster_k{k}", cl[k], test)
        Q1[f"km{k}"] = ctx.run("Q1", sp, f"kmeans_k{k}", km[k], test)
    Q1["cluster"] = ctx.run("Q1", sp, "cluster", csel, test)
    Q1["rl_v1"] = ctx.run("Q1", sp, "rl_v1", v1, test)
    Q1["rl_v2"] = ctx.run("Q1", sp, "rl_v2", v2, test)
    # ---- Q2 : picking policies (storage fixed: frequency)
    for pk in PICK:
        Q2[pk] = ctx.run("Q2", sp, "frequency", fasg, test, **kw_for(pk, "frequency", fasg))
    policy = agents["frequency"].policy_table() if sp == 0 else None
    for asg_m, sq in COMBO:
        Q2AS[(asg_m, sq)] = ctx.run("Q2c", sp, "frequency", fasg, test, batching="fcfs", assign=asg_m, seq=sq)
    # ---- Q3 : storage x picking matrix
    for pk in PICK:
        Q3[("random", pk)] = avg([ctx.run("Q3", sp, "random", r, test, **kw_for(pk, f"random{j}", r)) for j, r in enumerate(rnd)])
        for name, asg in plans.items():
            Q3[(name, pk)] = ctx.run("Q3", sp, name, asg, test, **kw_for(pk, name, asg))
    times = dict(rl_v1=t_v1, rl_v2=t_v2, rl_pick=statistics.mean(t_pick))
    print(f"split {sp + 1}/{a.splits} done  (plans {t1 - t0:.0f}s, simulations {time.time() - t1:.0f}s; "
          f"training RL v1 {t_v1:.0f}s, RL v2 {t_v2:.0f}s, RL picking {times['rl_pick']:.0f}s per plan)", flush=True)
    return dict(Q1=Q1, Q2=Q2, Q2AS=Q2AS, Q3=Q3, k=k_sel, policy=policy, runs=ctx.runs, times=times)


COMBO = [(x, y) for x in ("dynamic", "static", "balanced") for y in ("fcfs", "spt")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="archive/order_products__train.csv")
    ap.add_argument("--products", default="archive/products.csv")
    ap.add_argument("--splits", type=int, default=20)
    ap.add_argument("--orders", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=3, help="random layouts per split")
    ap.add_argument("--lam", type=float, default=LAM,
                    help="RL v2 pair weight, chosen with lam_validation.py (validation orders held out from TRAIN data)")
    ap.add_argument("--v1-episodes", type=int, default=4000)
    ap.add_argument("--rl-pick-episodes", type=int, default=300, help="training waves of the RL picking policy (single order picking)")
    ap.add_argument("--jobs", type=int, default=1, help="splits run in parallel processes")
    M.add_picking_args(ap)
    ap.add_argument("--out", default="results/csv/studies20_runs.csv")
    a = ap.parse_args()
    a.synthetic, a.split_seed = False, 0
    data = M.load_data(a)
    ctx = M.Ctx(data, M.mcfg_from_args(a), SimpleNamespace(split_seed=0))
    _WALK["w"] = ctx.walk
    secs, slots_of, D, dst, cap = R1.section_tables(ctx)
    G.update(ctx=ctx, a=a, tables=(secs, slots_of, D, dst, {s: k for k, s in enumerate(secs)}))
    print("LAYOUT: 15 racks R1-R15, 91 sections x 6 slots (3 levels x 2) = 546 slots = 546 SKUs; tour: ORDER START station -> "
          "pick stops -> PACKING station -> walk back to the order start station", flush=True)
    print(f"SKU={len(ctx.slots)} slots | pickers={ctx.mcfg.n_pickers} stations={ctx.mcfg.n_stations} | "
          f"batch = {ctx.mcfg.batch_orders} orders | splits={a.splits} | test orders per wave={a.orders} | "
          f"extra pick steps per level={ctx.mcfg.level_extra} | k*={M.K_STAR}, k grid={M.K_GRID} | LAM={a.lam}", flush=True)

    KS = M.K_GRID
    BATCH = ["batch-fcfs", "batch-similarity", "batch-section", "batch-optimized"]
    Q1, Q2, Q2AS, Q3 = (defaultdict(list) for _ in range(4))
    t_start = time.time()
    res = M.run_splits(one_split, range(a.splits), a.jobs)
    kchosen = [r["k"] for r in res]
    policy_split0 = res[0]["policy"]
    for r in res:
        for D_, src in ((Q1, "Q1"), (Q2, "Q2"), (Q2AS, "Q2AS"), (Q3, "Q3")):
            for key, v in r[src].items():
                D_[key].append(v)
    ctx.runs = [x for r in res for x in r["runs"]]
    print("\nTraining time per split (s, mean ± sd over the splits): " + ", ".join(
        f"{k} {statistics.mean(r['times'][k] for r in res):.1f} ± {statistics.pstdev([r['times'][k] for r in res]):.1f}"
        for k in ("rl_v1", "rl_v2", "rl_pick")))

    # ------------------------------ Table Q1
    rows = []
    names = [("random", "Random (baseline)", "-"), ("frequency", "Frequency (no clusters)", "-")] + \
            [(f"k{k}", f"Data mining: k = {k} clusters", str(k)) for k in KS] + \
            [(f"km{k}", f"K-means (Manhattan): k = {k} clusters", str(k)) for k in KS] + \
            [("cluster", "Data mining: k chosen on validation orders", f"{statistics.mean(kchosen):.0f} (mean)"),
             ("rl_v1", "RL v1 (constructive Q-learning)", "-"), ("rl_v2", "RL v2 (improvement Q-learning)", "-")]
    for key, label, k in names:
        row = [label, k, M.num(mean_key(Q1[key], "walk_m")), M.num(mean_key(Q1[key], "makespan")),
               M.num(mean_key(Q1[key], "avg_order_time"))]
        if key == "random":
            row += ["-", "-", "-"]
        else:
            row += [fi(improvements(Q1["random"], Q1[key], "walk_m")),
                    M.fmt_p(M.paired_p([r["walk_m"] for r in Q1["random"]], [r["walk_m"] for r in Q1[key]])),
                    fi(improvements(Q1["random"], Q1[key], "makespan"))]
        rows.append(row)
    M.table(f"Table Q1. Storage plans (batch picking: FCFS batching, dynamic assignment, FCFS sequence) - {a.orders} orders, {a.splits} splits",
            ["Storage method", "Clusters", "Walking (m)", "Makespan (steps)", "Avg order time (steps)",
             "Walking improvement vs Random (mean ± sd)", "p (paired t)", "Makespan improvement vs Random"], rows,
            "Improvement = reduction in %, a negative value = worse. RL does not form clusters: it places every SKU directly into a slot.\n"
            f"k chosen on validation orders per split: {kchosen}")

    # ------------------------------ Table Q2a / Q2b
    def q2_row(pk, base):
        r = Q2[pk]
        row = [PICK_LABEL[pk], M.num(mean_key(r, "batches")), M.num(mean_key(r, "avg_stops")), M.num(mean_key(r, "walk_m")),
               M.num(mean_key(r, "makespan")), M.num(mean_key(r, "avg_order_time")), M.num(mean_key(r, "station_wait")),
               f"{mean_key(r, 'picker_util'):.2f}"]
        return row + (["-"] * 6 if pk == base else imp_cols(Q2[base], r))
    head = ["Picking policy", "Tours", "Stops/tour", "Walking (m)", "Makespan", "Avg order time", "Station wait", "Picker util"]
    imp_head = lambda b: [f"Walking impr. vs {b}", "p", f"Makespan impr. vs {b}", "p", f"Order-time impr. vs {b}", "p"]
    M.table(f"Table Q2a. Single order picking - frequency storage, dynamic assignment, {a.orders} orders, {a.splits} splits",
            head + imp_head("single FCFS"), [q2_row(pk, "single-fcfs") for pk in ("single-fcfs", "single-spt", "single-rl")],
            "single order picking = every order is picked in its own tour (no batching) | FCFS = orders in arrival sequence | "
            "SPT = order with the shortest estimated TSP tour first | RL = learned policy that chooses FCFS, SPT or LPT at every decision (rl_pick.py).")
    M.table(f"Table Q2b. Batch picking ({ctx.mcfg.batch_orders} orders per batch) - frequency storage, dynamic assignment, FCFS sequence, "
            f"{a.orders} orders, {a.splits} splits",
            head + imp_head("batch FCFS"), [q2_row(pk, "batch-fcfs") for pk in BATCH],
            "fcfs = consecutive orders in arrival sequence | similarity = Jaccard similarity of SKUs | "
            "section = Jaccard similarity of the pick stops\n"
            "optimized = section batches improved by swapping orders between batches while the estimated tour gets shorter.")
    rows = [[PICK_LABEL[pk], M.num(mean_key(Q2[pk], "walk_m")), M.num(mean_key(Q2[pk], "makespan")),
             M.num(mean_key(Q2[pk], "avg_order_time"))] + (["-"] * 6 if pk == "single-fcfs" else imp_cols(Q2["single-fcfs"], Q2[pk]))
            for pk in PICK]
    M.table(f"Table Q2ab. All picking policies vs single order picking with FCFS - frequency storage, {a.orders} orders, {a.splits} splits",
            ["Picking policy", "Walking (m)", "Makespan", "Avg order time"] + imp_head("single FCFS"), rows,
            "Shows how much batching saves compared with picking every order separately.")

    # ------------------------------ Table Q2c
    rows = []
    base = Q2AS[("dynamic", "fcfs")]
    for asg_m, sq in COMBO:
        r = Q2AS[(asg_m, sq)]
        rows.append([asg_m, sq, M.num(mean_key(r, "makespan")), M.num(mean_key(r, "avg_order_time")),
                     M.num(mean_key(r, "walk_m")), M.num(mean_key(r, "station_wait")), f"{mean_key(r, 'picker_util'):.2f}"]
                    + (["-"] * 4 if (asg_m, sq) == ("dynamic", "fcfs") else imp_cols(base, r, ("makespan", "avg_order_time"))))
    M.table(f"Table Q2c. Assignment of batches to pickers and batch sequence - frequency storage, FCFS batching, "
            f"{ctx.mcfg.n_pickers} pickers, {a.orders} orders, {a.splits} splits",
            ["Assignment", "Sequence", "Makespan", "Avg order time", "Walking (m)", "Station wait", "Picker util",
             "Makespan impr. vs dynamic+FCFS", "p", "Order-time impr. vs dynamic+FCFS", "p"], rows,
            "dynamic = the next free picker takes the next batch | static = batches given to the pickers in advance (round robin)\n"
            "balanced = batches handed out longest first to the picker with the smallest estimated workload (LPT)\n"
            "fcfs = lowest batch number first | spt = batch with the shortest estimated tour first.")

    # ------------------------------ Table Q3 (long form) + matrices
    base0 = Q3[("random", "single-fcfs")]
    rows = []
    for st in ST:
        for pk in PICK:
            r = Q3[(st, pk)]
            row = [ST[st], PICK_LABEL[pk], M.num(mean_key(r, "walk_m")), M.num(mean_key(r, "makespan")),
                   M.num(mean_key(r, "avg_order_time"))]
            row += ["-", "-"] if st == "random" else \
                [fi(improvements(Q3[("random", pk)], r, "walk_m")),
                 M.fmt_p(M.paired_p([x["walk_m"] for x in Q3[("random", pk)]], [x["walk_m"] for x in r]))]
            row += ["-"] * 6 if (st, pk) == ("random", "single-fcfs") else imp_cols(base0, r)
            rows.append(row)
    M.table(f"Table Q3. Integrated policy: storage x picking - dynamic assignment, {a.orders} orders, {a.splits} splits",
            ["Storage", "Picking", "Walking (m)", "Makespan", "Avg order time",
             "Walking impr. vs Random (same picking)", "p"] + imp_head("Random + single FCFS"), rows,
            "Walking impr. vs Random (same picking) = effect of the storage plan alone | "
            "impr. vs Random + single FCFS = effect of the whole combination compared with the simplest system.")
    for key, label in (("walk_m", "Walking distance (m)"), ("makespan", "Makespan (steps)"), ("avg_order_time", "Avg order time (steps)")):
        vals = {(st, pk): mean_key(Q3[(st, pk)], key) for st in ST for pk in PICK}
        best = min(vals, key=vals.get)
        rows = [[PICK_LABEL[pk]] + [M.num(vals[(st, pk)]) + ("*" if (st, pk) == best else "") for st in ST] for pk in PICK]
        M.table(f"Table Q3-{key}. Matrix of the {label}: picking (rows) x storage (columns) - mean of {a.splits} splits",
                ["Picking \\ Storage"] + [ST[st] for st in ST], rows, "* = best combination (smallest value).")

    if policy_split0:
        print("\nRL picking policy (single order picking, frequency storage, split 1): state (progress 0-4, station backlog 0-3, spread 0/1) -> rule")
        for st_, rule in policy_split0.items():
            print(f"  {st_} -> {rule}")
        cnt = {r: sum(1 for v in policy_split0.values() if v == r) for r in ("fcfs", "spt", "lpt")}
        print(f"  states using fcfs / spt / lpt: {cnt['fcfs']} / {cnt['spt']} / {cnt['lpt']}")

    keys = ["study", "split", "strategy", "picking", "batching", "assign", "seq"] + \
           [k for k in ctx.runs[0] if k not in ("study", "split", "strategy", "picking", "batching", "assign", "seq")]
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(ctx.runs)
    print(f"\nAll runs written to {a.out} ({len(ctx.runs)} runs, {(time.time() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()