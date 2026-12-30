"""
check_sa.py  -  is SA a trustworthy "best known" reference at larger sizes?

Run first:
  python baselines.py --cost euclid --methods sa --kinds multi,random_dag --sizes 30,50 --limit 20 --sa-iters 200000 --out results/sa_long_euclid.csv
Then:
  python check_sa.py --cost euclid
It compares the normal SA (results/baselines_<cost>.csv) with a much longer SA run on the same
instances. A positive number means the long run found shorter assembly times, i.e. the
normal reference was that many percent too weak.
"""
import argparse
import csv
from collections import defaultdict

import numpy as np


def sa_times(path):
    return {(r["kind"], int(r["n"]), int(r["idx"])): float(r["time"])
            for r in csv.DictReader(open(path)) if r["method"] == "sa"}


ap = argparse.ArgumentParser()
ap.add_argument("--cost", default="euclid")
a = ap.parse_args()
base, long_ = sa_times(f"results/baselines_{a.cost}.csv"), sa_times(f"results/sa_long_{a.cost}.csv")
cells = defaultdict(list)
for k, t_long in long_.items():
    if k in base:
        cells[(k[0], k[1])].append(100 * (base[k] / t_long - 1))
print(f"Improvement of long SA over normal SA, % (positive = normal SA was weaker), {a.cost}")
for (kind, n), v in sorted(cells.items()):
    print(f"{kind:11s} n={n:<3d} mean {np.mean(v):5.2f}%   max {np.max(v):5.2f}%   ({len(v)} instances)")
