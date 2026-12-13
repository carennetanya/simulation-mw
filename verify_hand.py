"""verify_hand.py - checks the simulation against hand calculations on tiny waves.

Case 1: one order with one SKU, one picker.
    walking steps = d(start, stop) + d(stop, packing)
    completion    = walking + 3 (pick) + level extra + 4 + 1 (packing station: base + 1 order line)
Case 2: two one-SKU orders, one picker, single order picking (FCFS).
    the second tour starts after the first hand-over plus the walk back d(packing, start).
Case 3: the same two orders in one batch: one tour through both stops (exact TSP), packing 4 + 2.
Every case prints the hand value and the simulated value; the script stops with an error if they differ.
"""
from dataclasses import replace
import wh_sim as W
import manual_sim as M

cfg = replace(W.Cfg(), n_robots=4, n_stations=1, batch_orders=4)
lay = W.make_layout(cfg, 546)
walk = M.Walk(lay)
slots = M.ordered_slots(lay, walk)
st, s0 = walk.svc[0], walk.start
a, b = slots[0], slots[300]                     # a slot near the stations and one far away
plan = {"A": a, "B": b}
mc = replace(M.MCfg(), n_pickers=1)
ex = mc.level_extra
d = walk.d


def check(name, hand, sim):
    ok = all(abs(hand[k] - sim[k]) < 1e-9 for k in hand)
    print(f"{name:<38} hand {hand}  simulation { {k: sim[k] for k in hand} }  {'OK' if ok else 'DIFFERENT'}")
    assert ok, name


# case 1
r = M.simulate(walk, replace(mc, batch_orders=1), plan, [["A"]])
w = d[(s0, a.access)] + d[(a.access, st)]
check("1 order, 1 SKU", dict(steps=w, makespan=w + 3 + ex[a.level - 1] + 4 + 1), r)

# case 2
r = M.simulate(walk, replace(mc, batch_orders=1), plan, [["A"], ["B"]])
wa = d[(s0, a.access)] + d[(a.access, st)]
wb = d[(s0, b.access)] + d[(b.access, st)]
end1 = wa + 3 + ex[a.level - 1] + 5
end2 = end1 + d[(st, s0)] + wb + 3 + ex[b.level - 1] + 5
check("2 orders, single order picking", dict(steps=wa + d[(st, s0)] + wb, makespan=end2), r)

# case 3
r = M.simulate(walk, replace(mc, batch_orders=2), plan, [["A"], ["B"]])
x, y = a.access, b.access
w = min(d[(s0, x)] + d[(x, y)] + d[(y, st)], d[(s0, y)] + d[(y, x)] + d[(x, st)]) if x != y else d[(s0, x)] + d[(x, st)]
check("2 orders in one batch", dict(steps=w, makespan=w + 6 + ex[a.level - 1] + ex[b.level - 1] + 4 + 2), r)
print("all hand calculations agree with the simulation")
