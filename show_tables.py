"""
show_tables.py  -  print ONE compact table per cost model (easy to copy and paste).

Reads the CSV files that already exist in results/:
    results/baselines_<cost>.csv
    results/attention_<tag>_<cost>.csv      (one per trained model you evaluated)

Usage
    python show_tables.py                  # both cost models
    python show_tables.py --cost euclid    # only Env A
"""
import argparse
import csv
import glob
import os
from collections import defaultdict

import numpy as np


def read(path):
    d = defaultdict(dict)  # method -> {(kind, n, idx): (time, runtime)}
    for r in csv.DictReader(open(path)):
        d[r["method"]][(r["kind"], int(r["n"]), int(r["idx"]))] = (float(r["time"]), float(r["runtime_s"]))
    return d


def show(cost):
    base = f"results/baselines_{cost}.csv"
    if not os.path.exists(base):
        print(f"[{cost}] {base} not found - run baselines.py first\n")
        return
    data = read(base)
    for p in sorted(glob.glob(f"results/attention_*_{cost}.csv")):
        data.update(read(p))
    sa = data["sa"]
    attn = sorted((m for m in data if m not in ("random", "greedy", "sa", "dp") and not m.startswith("sw_")
                   and "_log_" not in m),
                  key=lambda m: (m.rsplit("_", 1)[0], "best" in m.rsplit("_", 1)[1]))
    methods = ["random", "greedy"] + attn
    groups = sorted({(k, n) for (k, n, _) in sa})
    w = max(13, max(len(m) for m in methods) + 2)

    def head(title):
        print(title)
        print(f"{'kind':11s}{'n':>4s}" + "".join(f"{('greedy-heur' if m == 'greedy' else m):>{w}s}" for m in methods))

    print(f"\n=== {cost.upper()}: gap vs SA (best known), % - lower is better ===")
    head("")
    for kind, n in groups:
        line = f"{kind:11s}{n:4d}"
        for m in methods:
            idxs = [i for (k, nn, i) in data[m] if k == kind and nn == n and (k, n, i) in sa]
            line += (f"{np.mean([100 * (data[m][(kind, n, i)][0] / sa[(kind, n, i)][0] - 1) for i in idxs]):{w - 1}.1f}%"
                     if idxs else f"{'-':>{w}s}")
        print(line)

    print(f"\n=== {cost.upper()}: mean time to solve one instance (seconds) ===")
    tm = ["sa", "greedy"] + attn
    print(f"{'kind':11s}{'n':>4s}" + "".join(f"{('greedy-heur' if m == 'greedy' else m):>{w}s}" for m in tm))
    for kind, n in groups:
        line = f"{kind:11s}{n:4d}"
        for m in tm:
            v = [data[m][(kind, n, i)][1] for (k, nn, i) in data[m] if k == kind and nn == n]
            line += f"{np.mean(v):{w}.3f}" if v else f"{'-':>{w}s}"
        print(line)
    print()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cost", default="both", choices=["both", "euclid", "kinematic"])
    a = ap.parse_args()
    for c in (["euclid", "kinematic"] if a.cost == "both" else [a.cost]):
        show(c)
