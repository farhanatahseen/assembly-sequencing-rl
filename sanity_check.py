"""
sanity_check.py  -  run this after writing/changing assembly_env.py.

Checks
  1. Gymnasium API compliance (gymnasium.utils.env_checker).
  2. Random masked rollouts are always feasible and the episode return equals
     -T(pi) * reward_scale (noise-free).
  3. Held-Karp DP (exact, with precedence) equals brute force on tiny instances.
  4. Reference table: random vs greedy vs optimal on each structure type / cost model.
"""
import itertools
import numpy as np
from gymnasium.utils.env_checker import check_env

from assembly_env import (AssemblySequencingEnv, CostModel, KINDS, make_instance,
                          transition_matrix, is_feasible, sequence_time)


# ----------------------------- reference solvers --------------------------- #
def optimal_dp(inst, cost):
    """Exact Held-Karp over feasible subsets. Practical for N <= 12."""
    n, C = inst.n, transition_matrix(inst, cost)
    pm = [sum(1 << j for j in range(n) if inst.pred[i, j]) for i in range(n)]
    INF = float("inf")
    dp = {}
    for i in range(n):
        if pm[i] == 0:
            dp[(1 << i, i)] = (C[n, i], [i])
    for mask in range(1, 1 << n):
        for last in range(n):
            if (mask, last) not in dp:
                continue
            cur, path = dp[(mask, last)]
            for i in range(n):
                if mask >> i & 1 or (pm[i] & ~mask):
                    continue
                key, val = (mask | 1 << i, i), cur + C[last, i]
                if val < dp.get(key, (INF, None))[0]:
                    dp[key] = (val, path + [i])
    full = (1 << n) - 1
    return min(dp[(full, l)] for l in range(n) if (full, l) in dp)


def brute_force(inst, cost):
    best, C = (float("inf"), None), transition_matrix(inst, cost)
    for perm in itertools.permutations(range(inst.n)):
        if is_feasible(inst, perm):
            best = min(best, (sequence_time(inst, perm, cost, C), list(perm)))
    return best


def greedy(inst, cost):
    n, C, prev, placed, seq = inst.n, transition_matrix(inst, cost), inst.n, np.zeros(inst.n, bool), []
    for _ in range(n):
        ok = [i for i in range(n) if not placed[i] and not (inst.pred[i] & ~placed).any()]
        i = min(ok, key=lambda k: C[prev, k])
        placed[i] = True
        seq.append(i)
        prev = i
    return sequence_time(inst, seq, cost), seq


def random_masked(inst, cost, rng):
    n, placed, seq = inst.n, np.zeros(inst.n, bool), []
    for _ in range(n):
        ok = [i for i in range(n) if not placed[i] and not (inst.pred[i] & ~placed).any()]
        i = int(rng.choice(ok))
        placed[i] = True
        seq.append(i)
    return sequence_time(inst, seq, cost), seq


# ----------------------------------- checks -------------------------------- #
def main():
    rng = np.random.default_rng(0)

    print("1) Gymnasium API check ...", end=" ")
    check_env(AssemblySequencingEnv(n_range=(6, 10), n_max=12, illegal="penalty"), skip_render_check=True)
    print("OK")

    print("2) Masked random rollouts: feasibility + return == -T(pi)*scale ...", end=" ")
    for cm in ("euclid", "kinematic"):
        env = AssemblySequencingEnv(n_range=(6, 20), n_max=20, cost=CostModel(cm))
        for ep in range(40):
            obs, info = env.reset(seed=ep)
            ret, done = 0.0, False
            while not done:
                a = int(rng.choice(np.flatnonzero(obs["mask"])))
                obs, r, done, _, info = env.step(a)
                ret += r
            seq = info["sequence"]
            assert is_feasible(env.inst, seq)
            assert np.isclose(ret, -sequence_time(env.inst, seq, env.cost) * env.reward_scale)
    print("OK")

    print("3) DP == brute force on N=6 ...", end=" ")
    for cm in ("euclid", "kinematic"):
        cost = CostModel(cm)
        for kind in KINDS:
            inst = make_instance(kind, 6, rng)
            assert np.isclose(optimal_dp(inst, cost)[0], brute_force(inst, cost)[0])
    print("OK")

    print("\n4) Reference table (N=10, 15 instances each; mean total time in seconds)")
    print(f"{'cost':10s} {'kind':11s} {'random':>8s} {'greedy':>8s} {'optimal':>8s} {'greedy gap':>11s}")
    for cm in ("euclid", "kinematic"):
        cost = CostModel(cm)
        for kind in KINDS:
            R, G, O = [], [], []
            for _ in range(15):
                inst = make_instance(kind, 10, rng)
                R.append(random_masked(inst, cost, rng)[0])
                G.append(greedy(inst, cost)[0])
                O.append(optimal_dp(inst, cost)[0])
            print(f"{cm:10s} {kind:11s} {np.mean(R):8.1f} {np.mean(G):8.1f} {np.mean(O):8.1f} "
                  f"{100 * (np.mean(G) / np.mean(O) - 1):10.1f}%")
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
