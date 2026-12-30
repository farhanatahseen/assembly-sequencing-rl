"""
aggregate.py  -  average results over training seeds (mean +- std across seeds).

Model naming it expects (from the commands you ran):
    attn, attn_s1, attn_s2        -> family "attn"   (seeds 0, 1, 2)
    mlp, mlp_s1, mlp_s2           -> family "mlp"
    nobias, nobias_s1, nobias_s2  -> family "nobias"
    attn_kin                      -> family "attn_kin" (single seed, no std)

Usage
    python aggregate.py                       # Env A (euclid)
    python aggregate.py --cost kinematic
Also writes results/summary_<cost>.csv (used later for figures).
"""
import argparse
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np


def read(path):
    return list(csv.DictReader(open(path)))


def load(cost):
    base = f"results/baselines_{cost}.csv"
    if not os.path.exists(base):
        raise SystemExit(f"{base} not found - run baselines.py first")
    sa, other = {}, defaultdict(dict)
    for r in read(base):
        key = (r["kind"], int(r["n"]), int(r["idx"]))
        if r["method"] == "sa":
            sa[key] = float(r["time"])
        elif r["method"] in ("random", "greedy"):
            other[r["method"]][key] = float(r["time"])
    # gaps[(family, decode, seed)][(kind, n)] = mean gap % vs SA over test instances
    acc = defaultdict(lambda: defaultdict(list))
    for p in sorted(glob.glob(f"results/attention_*_{cost}.csv")):
        for r in read(p):
            m = re.match(r"^(.*)_(greedy|best\d+)$", r["method"])
            if not m:
                continue
            tag, dec = m.groups()
            if tag.startswith("sw_") or tag.endswith("_log"):  # sweep / convergence-log runs are reported separately
                continue
            s = re.search(r"_s(\d+)$", tag)
            seed, fam = (int(s.group(1)), tag[:s.start()]) if s else (0, tag)
            key = (r["kind"], int(r["n"]), int(r["idx"]))
            if key in sa:
                acc[(fam, dec, seed)][(key[0], key[1])].append(100 * (float(r["time"]) / sa[key] - 1))
    gaps = {k: {c: float(np.mean(v)) for c, v in cells.items()} for k, cells in acc.items()}
    ref = {}
    for name, d in other.items():
        cells = defaultdict(list)
        for (k, n, i), t in d.items():
            if (k, n, i) in sa:
                cells[(k, n)].append(100 * (t / sa[(k, n, i)] - 1))
        ref[name] = {c: float(np.mean(v)) for c, v in cells.items()}
    return gaps, ref


def fmt(vals):
    if not vals:
        return "-"
    return f"{np.mean(vals):.2f}±{np.std(vals, ddof=1):.2f}" if len(vals) > 1 else f"{vals[0]:.2f}"


def main(cost, hard):
    gaps, ref = load(cost)
    fams = sorted({f for f, _, _ in gaps}, key=lambda f: (["attn", "mlp", "nobias"].index(f) if f in
                                                          ("attn", "mlp", "nobias") else 9, f))
    decs = sorted({d for _, d, _ in gaps}, key=lambda d: (d != "greedy", d))
    cells = sorted({c for g in gaps.values() for c in g})
    seeds = {(f, d): sorted(s for (ff, dd, s) in gaps if ff == f and dd == d) for f in fams for d in decs}
    out_rows = []
    for dec in decs:
        print(f"\n=== {cost.upper()}: {dec} decoding - gap vs SA (%), mean±std over training seeds ===")
        print("seeds per model: " + ", ".join(f"{f}={len(seeds[(f, dec)])}" for f in fams))
        print(f"{'kind':11s}{'n':>4s}{'random':>9s}{'greedy-heur':>13s}" + "".join(f"{f:>14s}" for f in fams))
        for kind, n in cells:
            line = f"{kind:11s}{n:4d}{ref['random'].get((kind, n), float('nan')):9.2f}" \
                   f"{ref['greedy'].get((kind, n), float('nan')):13.2f}"
            for f in fams:
                vals = [gaps[(f, dec, s)][(kind, n)] for s in seeds[(f, dec)] if (kind, n) in gaps[(f, dec, s)]]
                line += f"{fmt(vals):>14s}"
                if vals:
                    out_rows.append([cost, kind, n, f, dec, f"{np.mean(vals):.4f}",
                                     f"{np.std(vals, ddof=1) if len(vals) > 1 else 0:.4f}", len(vals)])
            print(line)

    hard_cells = [c for c in cells if c[0] in hard]
    if hard_cells:
        print(f"\n=== {cost.upper()}: summary over {', '.join(hard)} (all sizes), mean gap vs SA (%) ===")
        print(f"greedy heuristic: {np.mean([ref['greedy'][c] for c in hard_cells]):.2f}   "
              f"random: {np.mean([ref['random'][c] for c in hard_cells]):.2f}")
        for dec in decs:
            for f in fams:
                per_seed = [np.mean([gaps[(f, dec, s)][c] for c in hard_cells if c in gaps[(f, dec, s)]])
                            for s in seeds[(f, dec)] if all(c in gaps[(f, dec, s)] for c in hard_cells)]
                print(f"  {f:10s}{dec:8s}{fmt(per_seed):>14s}   (seeds used: {len(per_seed)})")
        print("\nPaired difference vs attn, same seed (positive = attention is better), percentage points:")
        for dec in decs:
            for f in fams:
                if f == "attn":
                    continue
                diffs = []
                for s in seeds[(f, dec)]:
                    if (("attn", dec, s) in gaps) and all(c in gaps[(f, dec, s)] and c in gaps[("attn", dec, s)]
                                                        for c in hard_cells):
                        diffs.append(np.mean([gaps[(f, dec, s)][c] - gaps[("attn", dec, s)][c] for c in hard_cells]))
                if diffs:
                    print(f"  {f:10s}{dec:8s} - attn: {fmt(diffs):>14s}   (seeds paired: {len(diffs)})")
    with open(f"results/summary_{cost}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cost", "kind", "n", "family", "decode", "mean_gap", "std_gap", "n_seeds"])
        w.writerows(out_rows)
    print(f"\nsaved results/summary_{cost}.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cost", default="euclid", choices=["euclid", "kinematic"])
    ap.add_argument("--hard", default="multi,random_dag", help="kinds used for the summary block")
    a = ap.parse_args()
    main(a.cost, a.hard.split(","))
