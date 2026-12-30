"""
make_test_sets.py  -  run ONCE. Creates the frozen test sets that every method
(greedy, ILP, OR-Tools, MLP, attention, ...) will be evaluated on.

Output: folder  test_sets/  with files like  multi_n20.pkl  (100 instances each).
Do NOT regenerate after you start running experiments, or results won't be comparable.
"""
import os
from assembly_env import KINDS, make_test_set, save_instances

SIZES = [10, 20, 30, 50]  # number of blocks
COUNT = 100  # instances per (kind, size)
SEED = 12345  # fixed seed -> reproducible

os.makedirs("test_sets", exist_ok=True)
for kind in KINDS:
    for n in SIZES:
        instances = make_test_set(kind, n, COUNT, seed=SEED + n)
        save_instances(instances, f"test_sets/{kind}_n{n}.pkl")
        print(f"saved test_sets/{kind}_n{n}.pkl  ({len(instances)} instances, "
              f"actual blocks = {instances[0].n})")
