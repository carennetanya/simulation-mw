# -*- coding: utf-8 -*-
"""rl_pick.py - reinforcement learning (tabular, Monte Carlo Q-learning) for the SEQUENCE of single order picking.

Decision : whenever a picker is free, which of the remaining orders (tours) does it take next?
Actions  : 0 = FCFS (lowest order number), 1 = SPT (shortest estimated tour), 2 = LPT (longest estimated tour)
           -> the agent learns WHEN which dispatching rule is best (RL selection of dispatching rules).
State    : (progress, station, spread)
           progress = share of the orders already taken, 5 classes (0-20%, ..., 80-100%)
           station  = backlog of the packing station (steps until it is free): 0, 1-10, 11-30, >30 -> 4 classes
           spread   = 1 if the estimated tours of the remaining orders differ a lot (max - min > 0.5 * mean), else 0
           -> 5 x 4 x 2 = 40 states, 3 actions
Reward   : at the end of a wave (episode), G = -(w * tau_mean / tau_mean_FCFS + (1 - w) * tau_max / tau_max_FCFS), i.e. the
           average order completion time and the makespan, each relative to FCFS on the same wave; default w = 0.5 (both count
           equally). The weight w is varied in sens_rlpick.py.
Update   : first-visit Monte Carlo (default, method="mc"), Q(s, a) <- Q(s, a) + alpha * (G - Q(s, a)) for every (s, a) visited
           in the episode. method="td" (Q-learning with a waiting-cost reward at every decision) is kept as an option; in tests it
           learned more slowly than "mc" (order-time improvement over FCFS 1.0% vs 6.0% after 300 waves on synthetic data).
Explore  : epsilon-greedy, epsilon falls linearly from 0.3 to 0.02 over the episodes (Equation (3.14) of the report).
Training : waves of n orders drawn at random from the TRAINING orders of the split, with the storage plan that is evaluated;
           the final greedy policy is evaluated on the test orders like every other rule.
"""
import random
from collections import defaultdict
from dataclasses import replace

ACTIONS = ("fcfs", "spt", "lpt")


class RLPicker:
    def __init__(self, seed=0, method="mc", alpha=0.1):
        self.Q = defaultdict(lambda: [0.0, 0.0, 0.0])
        self.eps, self.alpha, self.method = 0.0, alpha, method
        self.rng = random.Random(seed)
        self.reset(1.0, learn=False)

    def reset(self, scale, learn=True):
        self.visited, self.prev, self.t_prev, self.open_prev = [], None, 0.0, 0
        self.scale, self.cost, self.learn = scale, 0.0, learn

    @staticmethod
    def state(t, avail, batches, station_free, n_left, n_total):
        progress = min(4, int(5 * (1 - n_left / n_total)))
        backlog = max(0, min(station_free) - t)
        station = 0 if backlog <= 0 else 1 if backlog <= 10 else 2 if backlog <= 30 else 3
        est = [batches[b]["est"] for b in avail]
        mean = sum(est) / len(est)
        spread = int(len(est) > 1 and max(est) - min(est) > 0.5 * mean)
        return (progress, station, spread)

    def td_update(self, s, R):
        """Q-learning update of the previous decision (Equation (3.13) with gamma = 1); s = None at the end of the wave."""
        if self.prev is None or not self.learn: return
        ps, pa = self.prev
        target = R + (max(self.Q[s]) if s is not None else 0.0)
        self.Q[ps][pa] += self.alpha * (target - self.Q[ps][pa])

    def choose(self, t, avail, batches, station_free, n_left, n_total, n_open=None):
        s = self.state(t, avail, batches, station_free, n_left, n_total)
        if self.method == "td" and self.prev is not None:
            R = -(t - self.t_prev) * self.open_prev / self.scale   # waiting cost of all unfinished orders since the last decision
            self.cost += -R
            self.td_update(s, R)
        if self.rng.random() < self.eps:
            a = self.rng.randrange(3)
        else:
            q = self.Q[s]; a = q.index(max(q))          # ties -> the lowest action (FCFS)
        self.visited.append((s, a))
        self.prev, self.t_prev, self.open_prev = (s, a), t, (n_open if n_open is not None else n_left)
        if a == 0:
            return min(avail)
        if a == 1:
            return min(avail, key=lambda b: (batches[b]["est"], b))
        return min(avail, key=lambda b: (-batches[b]["est"], b))

    def policy_table(self):
        """greedy action of every visited state (for the report)"""
        return {s: ACTIONS[q.index(max(q))] for s, q in sorted(self.Q.items())}


def train(simulate, walk, cfg, slot_of, train_orders, n_orders=100, episodes=300, alpha=0.1, eps0=0.3, eps1=0.02,
          seed=0, single=True, method="mc", w=0.5):
    """returns a trained RLPicker (epsilon = 0, i.e. greedy). `simulate` is manual_sim.simulate.
    method = "td": Q-learning (SMDP) with a reward at every decision, R = -(time to the next decision) x (unfinished orders) / scale;
                   the rewards of a wave add up to -(sum of the order completion times) / scale, scale = n x tau_mean of FCFS.
    method = "mc": first-visit Monte Carlo with one return per wave, G = -(w * tau_mean / tau_mean_FCFS + (1 - w) * tau_max / tau_max_FCFS)."""
    rng = random.Random(seed)
    agent = RLPicker(seed, method, alpha)
    mc = replace(cfg, batch_items=0, batch_orders=1) if single else cfg
    pool = list(train_orders)
    for e in range(episodes):
        wave = rng.sample(pool, n_orders)
        ref = simulate(walk, mc, slot_of, wave, seq="fcfs")
        agent.eps = eps0 + (eps1 - eps0) * e / max(1, episodes - 1)
        agent.reset(n_orders * ref["avg_order_time"])
        r = simulate(walk, mc, slot_of, wave, seq="rl", chooser=agent)
        if method == "td":
            total = n_orders * r["avg_order_time"] / agent.scale          # = sum of completion times / scale
            agent.td_update(None, -(total - agent.cost))                   # rest of the waiting cost after the last decision
        else:
            G = -(w * r["avg_order_time"] / ref["avg_order_time"] + (1 - w) * r["makespan"] / ref["makespan"])
            for s, a in dict.fromkeys(agent.visited):
                agent.Q[s][a] += alpha * (G - agent.Q[s][a])
    agent.eps = 0.0
    agent.reset(1.0, learn=False)
    return agent