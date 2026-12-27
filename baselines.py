"""
baselines.py  -  non-learning baselines (no ILP needed).

Methods
  random : average of 10 random feasible orders (lower bound on how bad it can get)
  greedy : always place the cheapest next feasible block
  sa     : simulated annealing over feasible orders (strong "best known" reference)
  dp     : exact dynamic programming, only for N <= 12 (used to VALIDATE sa)

Usage
  python baselines.py --cost euclid              # all methods, all test sets
  python baselines.py --cost kinematic
  python baselines.py --cost euclid --methods greedy,sa --sizes 10,20 --limit 20   # quick test
  python baselines.py --summary results/baselines_euclid.csv                      # print table

Results are written to results/baselines_<cost>.csv (one row per instance and method).
"""
import argparse
import csv
import os
import time
from collections import defaultdict

import numpy as np

from assembly_env import CostModel, KINDS, load_instances, transition_matrix


# ----------------------------- helpers ------------------------------------- #
def seq_cost(Cl, n, seq):
    prev, total = n, 0.0
    for i in seq:
        total += Cl[prev][i]
        prev = i
    return total


def feasible_choices(inst, placed):
    return [i for i in range(inst.n) if not placed[i] and not (inst.pred[i] & ~placed).any()]


# ----------------------------- solvers -------------------------------------- #
def solve_random(inst, C, rng, samples=10):
    n, Cl, costs = inst.n, C.tolist(), []
    for _ in range(samples):
        placed, seq = np.zeros(n, bool), []
        for _ in range(n):
            i = int(rng.choice(feasible_choices(inst, placed)))
            placed[i] = True
            seq.append(i)
        costs.append(seq_cost(Cl, n, seq))
    return float(np.mean(costs)), None


def greedy_sequence(inst, C):
    n, placed, seq, prev = inst.n, np.zeros(inst.n, bool), [], inst.n
    for _ in range(n):
        ok = feasible_choices(inst, placed)
        i = min(ok, key=lambda k: C[prev, k])
        placed[i] = True
        seq.append(i)
        prev = i
    return seq


def solve_greedy(inst, C, rng=None):
    seq = greedy_sequence(inst, C)
    return seq_cost(C.tolist(), inst.n, seq), seq


def solve_dp(inst, C, rng=None):
    """Exact Held-Karp over feasible subsets. Practical for N <= 12."""
    n = inst.n
    pm = [sum(1 << j for j in range(n) if inst.pred[i, j]) for i in range(n)]
    dp = {(1 << i, i): (C[n, i], [i]) for i in range(n) if pm[i] == 0}
    for mask in range(1, 1 << n):
        for last in range(n):
            if (mask, last) not in dp:
                continue
            cur, path = dp[(mask, last)]
            for i in range(n):
                if mask >> i & 1 or (pm[i] & ~mask):
                    continue
                key, val = (mask | 1 << i, i), cur + C[last, i]
                if key not in dp or val < dp[key][0]:
                    dp[key] = (val, path + [i])
    full = (1 << n) - 1
    best = min(dp[(full, l)] for l in range(n) if (full, l) in dp)
    return float(best[0]), best[1]


def solve_sa(inst, C, rng, iters=None, t0=0.5, t1=0.005):
    """Simulated annealing; move = remove one block and re-insert it anywhere that
    keeps the order feasible (between its last predecessor and first successor)."""
    n, Cl = inst.n, C.tolist()
    iters = iters or min(1000 * n, 40000)
    preds = [np.flatnonzero(inst.pred[i]).tolist() for i in range(n)]
    succs = [np.flatnonzero(inst.pred[:, i]).tolist() for i in range(n)]
    seq = greedy_sequence(inst, C)
    cost = seq_cost(Cl, n, seq)
    best_cost, best_seq = cost, seq[:]
    pos = [0] * n
    for p, b in enumerate(seq):
        pos[b] = p
    for k in range(iters):
        temp = t0 * (t1 / t0) ** (k / iters)
        i = int(rng.integers(n))
        b = seq[i]
        # position of x once b is removed
        lo = max((pos[p] - (pos[p] > i) for p in preds[b]), default=-1) + 1
        hi = min((pos[s] - (pos[s] > i) for s in succs[b]), default=n - 1)
        if hi <= lo and lo == i:
            continue
        j = int(rng.integers(lo, hi + 1))
        rest = seq[:i] + seq[i + 1:]
        new = rest[:j] + [b] + rest[j:]
        new_cost = seq_cost(Cl, n, new)
        delta = new_cost - cost
        if delta < 0 or rng.random() < np.exp(-delta / temp):
            seq, cost = new, new_cost
            for p, x in enumerate(seq):
                pos[x] = p
            if cost < best_cost - 1e-12:
                best_cost, best_seq = cost, seq[:]
    return best_cost, best_seq


SOLVERS = {"random": solve_random, "greedy": solve_greedy, "sa": solve_sa, "dp": solve_dp}
MAX_DP_N = 12


# ----------------------------- runner --------------------------------------- #
def run(args):
    cost = CostModel(args.cost)
    sizes = [int(s) for s in args.sizes.split(",")]
    kinds = args.kinds.split(",")
    methods = args.methods.split(",")
    os.makedirs("results", exist_ok=True)
    out = args.out or f"results/baselines_{args.cost}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cost", "kind", "n", "idx", "method", "time", "runtime_s"])
        for kind in kinds:
            for n in sizes:
                path = f"test_sets/{kind}_n{n}.pkl"
                if not os.path.exists(path):
                    print("missing", path)
                    continue
                insts = load_instances(path)[: args.limit]
                for m in methods:
                    if m == "dp" and n > MAX_DP_N:
                        continue
                    t_start, vals = time.time(), []
                    for idx, inst in enumerate(insts):
                        rng = np.random.default_rng(1000 * n + idx)  # reproducible
                        C = transition_matrix(inst, cost)
                        t0 = time.time()
                        if m == "sa":
                            val, _ = solve_sa(inst, C, rng, iters=args.sa_iters, t0=args.sa_t0, t1=args.sa_t1)
                        elif m == "random":
                            val, _ = solve_random(inst, C, rng, samples=args.rand_samples)
                        else:
                            val, _ = SOLVERS[m](inst, C, rng)
                        w.writerow([args.cost, kind, n, idx, (args.label if args.label and len(methods) == 1 else m), f"{val:.4f}", f"{time.time() - t0:.4f}"])
                        vals.append(val)
                    print(f"{args.cost:9s} {kind:10s} n={n:<3d} {m:7s} mean={np.mean(vals):7.2f} "
                          f"({time.time() - t_start:5.1f}s total)", flush=True)
                f.flush()
    print("saved", out)
    summarize(out)


def summarize(path):
    rows = list(csv.DictReader(open(path)))
    by_inst = defaultdict(dict)
    for r in rows:
        by_inst[(r["kind"], int(r["n"]), int(r["idx"]))][r["method"]] = float(r["time"])
    agg = defaultdict(lambda: defaultdict(list))
    for (kind, n, _), d in by_inst.items():
        ref = min(d.values())  # best known on this instance
        for m, v in d.items():
            agg[(kind, n)][m].append((v, 100 * (v / ref - 1)))
    order = ["random", "greedy", "sa", "dp"]
    methods = sorted({r["method"] for r in rows}, key=lambda m: (order.index(m) if m in order else 99, m))
    print("\nMean assembly time (s)  [gap % vs best method on each instance]")
    print(f"{'kind':11s}{'n':>4s}" + "".join(f"{m:>18s}" for m in methods))
    for (kind, n), d in sorted(agg.items()):
        line = f"{kind:11s}{n:4d}"
        for m in methods:
            if m in d:
                t = np.mean([x[0] for x in d[m]])
                g = np.mean([x[1] for x in d[m]])
                line += f"{t:10.1f} [{g:5.1f}%]"
            else:
                line += f"{'-':>18s}"
        print(line)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cost", default="euclid", choices=["euclid", "kinematic"])
    ap.add_argument("--methods", default="random,greedy,sa,dp")
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--sizes", default="10,20,30,50")
    ap.add_argument("--limit", type=int, default=100, help="instances per test set")
    ap.add_argument("--out", default=None)
    ap.add_argument("--sa-iters", type=int, default=None, help="override SA iterations (for the reference check)")
    ap.add_argument("--sa-t0", type=float, default=0.5, help="SA start temperature (seconds)")
    ap.add_argument("--sa-t1", type=float, default=0.005, help="SA final temperature (seconds)")
    ap.add_argument("--rand-samples", type=int, default=10, help="random orders averaged per instance")
    ap.add_argument("--label", default=None, help="method name written to the CSV (single method runs only)")
    ap.add_argument("--summary", default=None, help="just print the table for a CSV")
    a = ap.parse_args()
    summarize(a.summary) if a.summary else run(a)
